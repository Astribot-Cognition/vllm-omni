# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint Cosmos3-Nano backbone: understanding and generation in one layer stack.

The checkpoint packs both towers into one transformer: every layer holds the
causal understanding projections and the generation cross-attention projections
side by side. The joint model keeps that layout (so the weights load by name)
but runs the towers in two passes:

``forward_und`` runs ``[source vision | text]`` once per request and returns the
per-layer K/V the generation stream cross-attends to; ``forward_gen`` then runs
``[clean source vision | noisy target vision]`` for one sigma, reusing them. The
two passes match the reference's packed pass because the understanding stream
never reads the generation stream.

Numerics follow the diffusers ``Cosmos3OmniTransformer`` the checkpoint was
trained with:

* RMSNorm normalises in fp32, casts to the weight dtype, then scales.
* Rotary frequencies stay fp32 across ``.to(dtype)``; angles are computed in
  fp32 and only cos/sin are cast.
* Attention is grouped-query SDPA (32 query heads over 8 key/value heads) with
  ``scale = 1/sqrt(head_dim)`` and no projection bias.

No tensor or sequence parallelism: the model runs on one device and keeps the
checkpoint's parameter names.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.layers.custom_op import CustomOp


@dataclass(frozen=True)
class JointBackboneConfig:
    """The subset of ``transformer/config.json`` the towers need."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    latent_channel: int
    latent_patch_size: int
    rms_norm_eps: float
    rope_theta: float
    rope_axes_dim: tuple[int, int, int]
    timestep_scale: float = 0.001
    hidden_act: str = "silu"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JointBackboneConfig:
        return cls(
            hidden_size=int(raw["hidden_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            intermediate_size=int(raw["intermediate_size"]),
            latent_channel=int(raw["latent_channel"]),
            latent_patch_size=int(raw["latent_patch_size"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            rope_axes_dim=tuple(int(value) for value in raw["rope_axes_dim"]),
            timestep_scale=float(raw.get("timestep_scale", 0.001)),
            hidden_act=str(raw.get("hidden_act", "silu")),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> JointBackboneConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def patch_latent_dim(self) -> int:
        return self.latent_channel * self.latent_patch_size**2


class JointRMSNorm(CustomOp):
    """RMSNorm with a vLLM fused CUDA path and a PyTorch reference path."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward_cuda(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # CustomOp dispatches by platform, not tensor device; keep CPU tests on
        # the native reference instead of calling the CUDA kernel.
        if not hidden_states.is_cuda:
            return self.forward_native(hidden_states)
        from vllm import _custom_ops as ops

        dimension = hidden_states.shape[-1]
        flat = hidden_states.reshape(-1, dimension)
        output = torch.empty_like(flat)
        ops.rms_norm(output, flat, self.weight.data, self.eps)
        return output.view_as(hidden_states)

    def forward_native(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return hidden_states * self.weight


class JointMLP(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class JointTimestepEmbedding(nn.Module):
    """Sine/cosine features followed by the two-layer SiLU MLP, both fp32."""

    def __init__(self, hidden_size: int, num_channels: int = 256, max_period: float = 10000.0):
        super().__init__()
        self.half_dim = num_channels // 2
        self.max_period = max_period
        self.linear_1 = nn.Linear(num_channels, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.act = nn.SiLU()
        # A device buffer, so a step never copies pageable host memory into the
        # graph: that copy synchronizes the stream and forbids capture.
        exponent = -math.log(self.max_period) * torch.arange(self.half_dim, dtype=torch.float32)
        self.register_buffer("frequencies", torch.exp(exponent / self.half_dim), persistent=False)

    def features(self, timesteps: torch.Tensor) -> torch.Tensor:
        arguments = timesteps.float()[:, None] * self.frequencies[None, :]
        embedding = torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)
        return torch.cat([embedding[:, self.half_dim :], embedding[:, : self.half_dim]], dim=-1)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        features = self.features(timesteps).to(self.linear_1.weight.dtype)
        return self.linear_2(self.act(self.linear_1(features)))


class JointRotaryEmbedding(nn.Module):
    """mRoPE cos/sin for the joint sequence.

    ``position_ids`` is ``[3, N]`` in ``(t, h, w)`` order. Frequencies stay fp32:
    a bf16 frequency rounds every angle by a position-dependent amount.
    """

    def __init__(self, head_dim: int, rope_theta: float, rope_axes_dim: tuple[int, int, int]):
        super().__init__()
        self.head_dim = head_dim
        self.rope_axes_dim = rope_axes_dim
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        reference = self.inv_freq
        super()._apply(fn, recurse)
        self.inv_freq = reference.to(self.inv_freq.device)
        return self

    def _interleave(self, freqs: torch.Tensor) -> torch.Tensor:
        freqs = freqs.clone()
        result = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = self.rope_axes_dim[dim] * 3
            index = slice(offset, length, 3)
            result[..., index] = freqs[dim, ..., index]
        return result

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        batched = position_ids.ndim == 3
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(1)
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        positions = position_ids[:, :, None, :].float()
        with torch.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = inv_freq @ positions
        freqs = self._interleave(freqs.transpose(2, 3))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        if not batched:
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


def rotate_half(hidden: torch.Tensor) -> torch.Tensor:
    half = hidden.shape[-1] // 2
    return torch.cat((-hidden[..., half:], hidden[..., :half]), dim=-1)


def _apply_rope(hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``[B, S, H, D]`` with ``[B, S, D]`` cos/sin; ``[S, H, D]`` works too."""
    head_axis = 2 if hidden.ndim == 4 else 1
    return hidden * cos.unsqueeze(head_axis) + rotate_half(hidden) * sin.unsqueeze(head_axis)


def _fused_qk_rope_table(cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    """Pack the mRoPE table once per forward, or return None for the eager path."""
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import pack_qk_norm_rope_table

    half = cos.shape[-1] // 2
    # The table is already per-request; flatten batch and sequence before packing.
    return pack_qk_norm_rope_table(
        cos[..., :half].reshape(-1, half),
        sin[..., :half].reshape(-1, half),
        1,
        dtype=cos.dtype,
        activation_dtype=cos.dtype,
        head_dim=cos.shape[-1],
    )


def _gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped-query SDPA over ``[B, S, H, D]`` tensors, returned as ``[B, S, H*D]``.

    ``attn_mask`` follows SDPA: broadcastable to ``[B, 1, S, S_kv]`` with True
    marking the keys a query may read. The generation stream uses it to hide the
    right-padded text keys the reference masks out.
    """
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=causal,
        enable_gqa=True,
    )
    return out.transpose(1, 2).flatten(-2, -1)


class JointAttention(nn.Module):
    """Both projection sets the checkpoint stores under ``self_attn``.

    The understanding stream owns ``to_q/k/v/out`` with per-head q/k norms and a
    causal self-attention; the generation stream owns ``add_q/k/v_proj`` with
    their own norms and cross-attends to ``[understanding K/V | own K/V]``.
    """

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        hidden_size = config.hidden_size
        self.num_attention_heads = heads
        self.num_key_value_heads = kv_heads
        self.head_dim = head_dim
        # Q, K and V share one matmul: one [hidden, q+k+v] GEMM beats three
        # narrow ones. ``load_joint_weights`` concatenates the checkpoint's
        # separate projections into these parameters.
        self.qkv = nn.Linear(hidden_size, (heads + 2 * kv_heads) * head_dim, bias=False)
        self.to_out = nn.Linear(heads * head_dim, hidden_size, bias=False)
        self.norm_q = JointRMSNorm(head_dim, eps=config.rms_norm_eps)
        self.norm_k = JointRMSNorm(head_dim, eps=config.rms_norm_eps)
        self.add_qkv = nn.Linear(hidden_size, (heads + 2 * kv_heads) * head_dim, bias=False)
        self.to_add_out = nn.Linear(heads * head_dim, hidden_size, bias=False)
        self.norm_added_q = JointRMSNorm(head_dim, eps=config.rms_norm_eps)
        self.norm_added_k = JointRMSNorm(head_dim, eps=config.rms_norm_eps)

    def _qk_norm_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_table: torch.Tensor | None,
        norm_q: JointRMSNorm,
        norm_k: JointRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rope_table is None:
            query = norm_q(query)
            key = norm_k(key)
            return _apply_rope(query, cos, sin), _apply_rope(key, cos, sin)
        from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qk_norm_rope

        batch, length, _, head_dim = query.shape
        query = query.reshape(batch * length, -1, head_dim)
        key = key.reshape(batch * length, -1, head_dim)
        query, key = fused_qk_norm_rope(
            query,
            key,
            norm_q.weight,
            norm_k.weight,
            rope_table,
            norm_q.eps,
            head_dim=head_dim,
            rotary_dim=head_dim,
            interleaved=False,
        )
        return query.view(batch, length, -1, head_dim), key.view(batch, length, -1, head_dim)

    def und(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length = hidden_states.shape[:2]
        query, key, value = self.qkv(hidden_states).split(
            [
                self.num_attention_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
            ],
            dim=-1,
        )
        query = query.view(batch, length, self.num_attention_heads, self.head_dim)
        key = key.view(batch, length, self.num_key_value_heads, self.head_dim)
        value = value.view(batch, length, self.num_key_value_heads, self.head_dim)
        query, key = self._qk_norm_rope(query, key, cos, sin, rope_table, self.norm_q, self.norm_k)
        return self.to_out(_gqa_attention(query, key, value, causal=True)), key, value

    def gen(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_key: torch.Tensor,
        cached_value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        rope_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length = hidden_states.shape[:2]
        query, key, value = self.add_qkv(hidden_states).split(
            [
                self.num_attention_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
            ],
            dim=-1,
        )
        query = query.view(batch, length, self.num_attention_heads, self.head_dim)
        key = key.view(batch, length, self.num_key_value_heads, self.head_dim)
        value = value.view(batch, length, self.num_key_value_heads, self.head_dim)
        query, key = self._qk_norm_rope(query, key, cos, sin, rope_table, self.norm_added_q, self.norm_added_k)
        return self.to_add_out(
            _gqa_attention(
                query,
                torch.cat([cached_key, key], dim=1),
                torch.cat([cached_value, value], dim=1),
                causal=False,
                attn_mask=attn_mask,
            )
        )


class JointLayer(nn.Module):
    """One decoder layer holding both pre-norm streams, mirroring the checkpoint."""

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        self.input_layernorm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm_moe_gen = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_moe_gen = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = JointAttention(config)
        self.mlp = JointMLP(config.hidden_size, config.intermediate_size)
        self.mlp_moe_gen = JointMLP(config.hidden_size, config.intermediate_size)

    def forward_und(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention, key, value = self.self_attn.und(self.input_layernorm(hidden_states), cos, sin, rope_table)
        hidden_states = hidden_states + attention
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), key, value

    def forward_gen(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_key: torch.Tensor,
        cached_value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        rope_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self.self_attn.gen(
            self.input_layernorm_moe_gen(hidden_states),
            cos,
            sin,
            cached_key,
            cached_value,
            attn_mask,
            rope_table,
        )
        hidden_states = hidden_states + attention
        return hidden_states + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(hidden_states))


@dataclass
class UndState:
    """What ``forward_und`` hands to every generation step."""

    hidden: torch.Tensor
    vision: torch.Tensor
    caches: list[tuple[torch.Tensor, torch.Tensor]]


class Cosmos3JointBackbone(nn.Module):
    """Both towers of the joint model, sharing one embedding and one rotary table."""

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(1, config.hidden_size)  # resized by the loader
        self.proj_in = nn.Linear(config.patch_latent_dim, config.hidden_size, bias=True)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_latent_dim, bias=True)
        self.layers = nn.ModuleList(JointLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_moe_gen = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.time_embedder = JointTimestepEmbedding(config.hidden_size)
        self.rotary = JointRotaryEmbedding(config.head_dim, config.rope_theta, config.rope_axes_dim)
        self.grid: tuple[int, int] | None = None

    def patchify(self, latent: torch.Tensor) -> torch.Tensor:
        """``[B, C, T, H, W]`` → ``[B, T*Hp*Wp, C*p*p]`` in the checkpoint's order."""
        patch = self.config.latent_patch_size
        batch, channels, time, height, width = latent.shape
        if height % patch or width % patch:
            raise ValueError(f"latent {height}x{width} is not a multiple of the patch size {patch}")
        reshaped = latent.reshape(batch, channels, time, height // patch, patch, width // patch, patch)
        return torch.einsum("bcthpwq->bthwpqc", reshaped).reshape(batch, -1, patch * patch * channels)

    def unpatchify(self, patches: torch.Tensor, *, grid: tuple[int, int], time: int = 1) -> torch.Tensor:
        """``[B, T*Hp*Wp, C*p*p]`` → ``[B, C, T, H, W]``."""
        patch = self.config.latent_patch_size
        channels = self.config.latent_channel
        height, width = grid
        batch = patches.shape[0]
        reshaped = patches.reshape(batch, time, height, width, patch, patch, channels)
        latent = torch.einsum("bthwpqc->bcthpwq", reshaped)
        return latent.reshape(batch, channels, time, height * patch, width * patch)

    def forward_und(
        self,
        source_latent: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> UndState:
        """Run ``[source vision | text]`` once and return the K/V the GEN steps need."""
        dtype = next(self.parameters()).dtype
        latent = source_latent.to(dtype)
        vision = self.proj_in(self.patchify(latent)).to(dtype)
        text = self.embed_tokens(input_ids)
        vision_tokens = vision.shape[1]
        if position_ids.shape[-1] != vision_tokens + text.shape[1]:
            raise ValueError(
                f"position ids cover {position_ids.shape[-1]} tokens but the pack has "
                f"{vision_tokens} vision + {text.shape[1]} text"
            )
        patch = self.config.latent_patch_size
        self.grid = (latent.shape[-2] // patch, latent.shape[-1] // patch)
        hidden_states = torch.cat([vision, text], dim=1)
        # ``rotary`` reads the triple as ``[3, B, N]``; the pack carries ``[B, 3, N]``.
        cos, sin = self.rotary(position_ids.to(hidden_states.device).transpose(0, 1), dtype=dtype)
        rope_table = _fused_qk_rope_table(cos, sin)
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            hidden_states, key, value = layer.forward_und(hidden_states, cos, sin, rope_table)
            caches.append((key, value))
        return UndState(hidden=self.norm(hidden_states), vision=vision, caches=caches)

    def forward_gen(
        self,
        noisy_latent: torch.Tensor,
        sigma: torch.Tensor | float,
        state: UndState,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """One generation step: predict the velocity for ``noisy_latent``.

        ``attention_mask`` is the pack's text padding mask (``[1, 1, 1, seq]``,
        True where a key is real). It hides the padded text keys from the
        cross-attention, as the reference run does.
        """
        if self.grid is None:
            raise RuntimeError("forward_gen needs a preceding forward_und for the patch grid")
        dtype = next(self.parameters()).dtype
        batch = noisy_latent.shape[0]
        noisy = self.proj_in(self.patchify(noisy_latent.to(dtype))).to(dtype)
        timesteps = torch.as_tensor(sigma, device=noisy.device).reshape(-1) * 1000 * self.config.timestep_scale
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(batch)
        noise_level = self.time_embedder(timesteps).to(dtype)
        noisy = noisy + noise_level[:, None, :]
        hidden_states = torch.cat([state.vision, noisy], dim=1)
        if position_ids.shape[-1] != hidden_states.shape[1]:
            raise ValueError(
                f"generation position ids cover {position_ids.shape[-1]} tokens but the stream has "
                f"{hidden_states.shape[1]}"
            )
        cos, sin = self.rotary(position_ids.to(hidden_states.device).transpose(0, 1), dtype=dtype)
        rope_table = _fused_qk_rope_table(cos, sin)
        for layer, (cached_key, cached_value) in zip(self.layers, state.caches):
            hidden_states = layer.forward_gen(
                hidden_states, cos, sin, cached_key, cached_value, attention_mask, rope_table
            )
        final_hidden = self.norm_moe_gen(hidden_states)
        predicted = self.proj_out(final_hidden[:, state.vision.shape[1] :])
        velocity = self.unpatchify(predicted, grid=self.grid)
        if return_hidden:
            return velocity, final_hidden
        return velocity


SKIPPED_PREFIXES = ("lm_head.", "audio_", "action_")


def is_joint_key(name: str) -> bool:
    """Whether a checkpoint key belongs to the joint towers (everything but the unused heads)."""
    return not name.startswith(SKIPPED_PREFIXES)


_FUSED_PROJECTIONS = (
    ("self_attn.to_q.weight", "self_attn.to_k.weight", "self_attn.to_v.weight", "self_attn.qkv.weight"),
    (
        "self_attn.add_q_proj.weight",
        "self_attn.add_k_proj.weight",
        "self_attn.add_v_proj.weight",
        "self_attn.add_qkv.weight",
    ),
)


def _fuse_projection_weights(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Concatenate each layer's separate Q/K/V projections into one parameter.

    The checkpoint stores them apart; the module keeps one ``[q+k+v, hidden]``
    matrix so the forward runs a single matmul. A layer that carries only some
    of the three projections is an error: the fused parameter would keep its
    initial values for the missing part, which the loader cannot detect later.
    """
    fused = dict(state)
    for q_suffix, k_suffix, v_suffix, target_suffix in _FUSED_PROJECTIONS:
        prefixes = {name[: -len(q_suffix)] for name in state if name.endswith(q_suffix)}
        for prefix in prefixes:
            names = [f"{prefix}{suffix}" for suffix in (q_suffix, k_suffix, v_suffix)]
            missing = [name for name in names if name not in state]
            if missing:
                raise ValueError(f"incomplete Q/K/V projections for {prefix}: missing {missing}")
            if f"{prefix}{target_suffix}" in state:
                raise ValueError(f"{prefix}{target_suffix} is already fused; the state carries both layouts")
            fused[f"{prefix}{target_suffix}"] = torch.cat([state[name] for name in names], dim=0).contiguous()
            for name in names:
                fused.pop(name, None)
    return fused


def load_joint_weights(
    model: Cosmos3JointBackbone,
    state: dict[str, torch.Tensor],
    *,
    vocab_size: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load both towers from an export state dict.

    Every tensor the towers own must be present. ``lm_head`` and the unused
    audio/action heads are skipped on purpose and reported back to the caller.
    The timestep embedder stays fp32, matching the reference run.

    Build the module on the CPU and let this loader move it: constructing it on
    the GPU first materialises every parameter in fp32 (about 54 GiB for this
    checkpoint) before the cast to bf16.
    """
    embed = state.get("embed_tokens.weight")
    if embed is None:
        raise ValueError("export state has no embed_tokens.weight")
    if vocab_size is not None and embed.shape[0] != vocab_size:
        raise ValueError(f"tokenizer vocabulary {vocab_size} does not match the checkpoint {embed.shape[0]}")
    device = next(model.parameters()).device
    model.embed_tokens = nn.Embedding(embed.shape[0], model.config.hidden_size).to(device)

    wanted: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for name, tensor in state.items():
        if is_joint_key(name):
            wanted[name] = tensor.to(dtype)
        else:
            skipped.append(name)
    wanted = _fuse_projection_weights(wanted)
    incompatible = model.load_state_dict(wanted, strict=False)
    if incompatible.missing_keys:
        raise ValueError(f"joint backbone is missing weights: {sorted(incompatible.missing_keys)[:6]}")
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected weights for the joint backbone: {sorted(incompatible.unexpected_keys)[:6]}")
    model.to(device=device, dtype=dtype)
    model.time_embedder.to(torch.float32)
    model.eval()
    return {"loaded": len(wanted), "skipped": len(skipped)}


__all__ = [
    "Cosmos3JointBackbone",
    "JointAttention",
    "JointBackboneConfig",
    "JointLayer",
    "JointMLP",
    "JointRMSNorm",
    "JointRotaryEmbedding",
    "JointTimestepEmbedding",
    "UndState",
    "is_joint_key",
    "load_joint_weights",
    "rotate_half",
]

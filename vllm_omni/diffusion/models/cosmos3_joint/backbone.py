# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Understanding tower of the joint Cosmos3-Nano model.

The joint model runs two decoder streams over one packed sequence: a causal
understanding stream over ``[source vision | text]`` and a generation stream
over ``[clean source vision | noisy target vision]``. This module implements the
understanding stream only; it is what the readout heads decode from.

The layer numerics follow the diffusers ``Cosmos3OmniTransformer`` the
checkpoint was trained with, not the TRT-LLM port in ``models/cosmos3``:

* RMSNorm normalises in fp32 and multiplies by an fp32 weight before casting the
  result back, so the normalisation sees more than bf16 precision.
* Rotary embeddings are computed in fp32 from the mRoPE position ids and cast to
  the residual dtype, with the H and W frequency chunks interleaved into the T
  chunk exactly as ``apply_interleaved_mrope`` does.
* Attention is causal over the understanding stream, with grouped-query sharing
  (32 query heads over 8 key/value heads) and no bias in the projections.

No tensor or sequence parallelism: the whole model runs on one device, and the
weights are stored under the checkpoint's own parameter names so loading is a
prefix-filtered ``load_state_dict``.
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


@dataclass(frozen=True)
class JointBackboneConfig:
    """The subset of ``transformer/config.json`` the understanding tower needs."""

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
            hidden_act=str(raw.get("hidden_act", "silu")),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> JointBackboneConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def patch_latent_dim(self) -> int:
        return self.latent_channel * self.latent_patch_size**2


class JointRMSNorm(nn.Module):
    """RMSNorm that normalises in fp32 and scales by an fp32 copy of its weight."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Match diffusers RMSNorm: normalise in fp32, cast to the weight's dtype,
        # then scale. Casting before the multiply (rather than after) is what the
        # checkpoint was trained with.
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return hidden_states * self.weight


class JointMLP(nn.Module):
    """SwiGLU feed-forward used by the understanding stream."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class JointRotaryEmbedding(nn.Module):
    """mRoPE cos/sin for the joint sequence.

    ``position_ids`` is ``[3, N]`` in ``(t, h, w)`` order. Frequencies are
    computed in fp32 and only then cast, because bf16 cannot represent
    consecutive integer positions past 256.
    """

    def __init__(self, head_dim: int, rope_theta: float, rope_axes_dim: tuple[int, int, int]):
        super().__init__()
        self.head_dim = head_dim
        self.rope_axes_dim = rope_axes_dim
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        """Keep the frequencies in fp32 across ``.to(dtype)``.

        The reference keeps them fp32: casting them to bf16 rounds every angle,
        which drifts with the position index and changes the attention output.
        """
        reference = self.inv_freq
        super()._apply(fn, recurse)
        # Restore the pre-cast fp32 values: casting to bf16 first and widening
        # back would keep the rounding this override exists to avoid.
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
        cos = emb.cos()
        sin = emb.sin()
        if not batched:
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        return cos.to(dtype=dtype), sin.to(dtype=dtype)


def rotate_half(hidden: torch.Tensor) -> torch.Tensor:
    half = hidden.shape[-1] // 2
    return torch.cat((-hidden[..., half:], hidden[..., :half]), dim=-1)


class JointUndAttention(nn.Module):
    """Causal self-attention of the understanding stream."""

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        self.num_attention_heads = heads
        self.num_key_value_heads = kv_heads
        self.head_dim = head_dim
        hidden_size = config.hidden_size
        self.to_q = nn.Linear(hidden_size, heads * head_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
        self.to_out = nn.Linear(heads * head_dim, hidden_size, bias=False)
        self.norm_q = JointRMSNorm(head_dim, eps=config.rms_norm_eps)
        self.norm_k = JointRMSNorm(head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        length = hidden_states.shape[0]
        query = self.norm_q(self.to_q(hidden_states).view(length, self.num_attention_heads, self.head_dim))
        key = self.norm_k(self.to_k(hidden_states).view(length, self.num_key_value_heads, self.head_dim))
        value = self.to_v(hidden_states).view(length, self.num_key_value_heads, self.head_dim)

        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin

        query, key, value = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (query, key, value))
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)
        out = out.squeeze(0).transpose(0, 1).flatten(-2, -1)
        return self.to_out(out)


class JointUndLayer(nn.Module):
    """One understanding-stream decoder layer (attention, then SwiGLU)."""

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        self.input_layernorm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = JointUndAttention(config)
        self.mlp = JointMLP(config.hidden_size, config.intermediate_size)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), cos, sin)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Cosmos3JointUndBackbone(nn.Module):
    """``[source vision | text]`` understanding tower.

    Parameter names match the checkpoint, so the export loads with a plain
    prefix-filtered ``load_state_dict``:

    ``embed_tokens``, ``proj_in``, ``layers.{i}.{input_layernorm,
    post_attention_layernorm,self_attn.*,mlp.*}``, ``norm``.
    """

    def __init__(self, config: JointBackboneConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(1, config.hidden_size)  # resized by the loader
        self.proj_in = nn.Linear(config.patch_latent_dim, config.hidden_size, bias=True)
        self.layers = nn.ModuleList(JointUndLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = JointRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary = JointRotaryEmbedding(config.head_dim, config.rope_theta, config.rope_axes_dim)

    def patchify(self, latent: torch.Tensor) -> torch.Tensor:
        """``[1, C, T, H, W]`` → ``[T*Hp*Wp, C*p*p]`` in the checkpoint's order."""
        patch = self.config.latent_patch_size
        latent = latent.squeeze(0)
        channels, time, height, width = latent.shape
        if height % patch or width % patch:
            raise ValueError(f"latent {height}x{width} is not a multiple of the patch size {patch}")
        patches_h, patches_w = height // patch, width // patch
        reshaped = latent.reshape(channels, time, patches_h, patch, patches_w, patch)
        return torch.einsum("cthpwq->thwpqc", reshaped).reshape(-1, patch * patch * channels)

    def forward(
        self,
        source_latent: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run the tower over ``[source vision | text]`` and return the final norm.

        ``source_latent`` is the encoded reference frame ``[1, C, 1, H, W]``,
        ``input_ids`` the packed prompt ``[L]``, and ``position_ids`` the mRoPE
        ids ``[3, N]`` whose first ``N - L`` entries belong to the vision block.
        """
        dtype = next(self.parameters()).dtype
        # The reference casts each vision block to the residual dtype before it is
        # patchified, so the patchify reshape already runs in bf16.
        vision = self.proj_in(self.patchify(source_latent.to(dtype)))
        text = self.embed_tokens(input_ids)
        vision_tokens = vision.shape[0]
        if position_ids.shape[-1] != vision_tokens + text.shape[0]:
            raise ValueError(
                f"position ids cover {position_ids.shape[-1]} tokens but the pack has "
                f"{vision_tokens} vision + {text.shape[0]} text"
            )
        hidden_states = torch.cat([vision, text], dim=0)
        cos, sin = self.rotary(position_ids.to(hidden_states.device), dtype=dtype)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin)
        return self.norm(hidden_states)


UND_PREFIXES = ("embed_tokens.", "proj_in.", "norm.")
UND_LAYER_PREFIXES = (
    "input_layernorm.",
    "post_attention_layernorm.",
    "self_attn.to_q.",
    "self_attn.to_k.",
    "self_attn.to_v.",
    "self_attn.to_out.",
    "self_attn.norm_q.",
    "self_attn.norm_k.",
    "mlp.gate_proj.",
    "mlp.up_proj.",
    "mlp.down_proj.",
)


def is_und_key(name: str) -> bool:
    """Whether a checkpoint key belongs to the understanding tower."""
    if name.startswith(UND_PREFIXES):
        return True
    if not name.startswith("layers."):
        return False
    parts = name.split(".", 2)
    return len(parts) == 3 and parts[2].startswith(UND_LAYER_PREFIXES)


def load_und_weights(
    model: Cosmos3JointUndBackbone,
    state: dict[str, torch.Tensor],
    *,
    vocab_size: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load the understanding tower from an export state dict.

    Every tensor the tower owns must be present. The generation stream, the
    output projection, ``lm_head`` and the unused audio/action heads are skipped
    on purpose and reported back to the caller.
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
        if is_und_key(name):
            wanted[name] = tensor.to(dtype)
        else:
            skipped.append(name)
    incompatible = model.load_state_dict(wanted, strict=False)
    if incompatible.missing_keys:
        raise ValueError(f"understanding tower is missing weights: {sorted(incompatible.missing_keys)[:6]}")
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected weights for the understanding tower: {sorted(incompatible.unexpected_keys)[:6]}")
    model.to(device=device, dtype=dtype).eval()
    return {"loaded": len(wanted), "skipped": len(skipped)}


__all__ = [
    "Cosmos3JointUndBackbone",
    "JointBackboneConfig",
    "JointMLP",
    "JointRMSNorm",
    "JointRotaryEmbedding",
    "JointUndAttention",
    "JointUndLayer",
    "load_und_weights",
    "rotate_half",
]

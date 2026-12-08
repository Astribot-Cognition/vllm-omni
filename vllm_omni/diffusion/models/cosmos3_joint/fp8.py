# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FP8 policies for the Cosmos3 joint generation tower.

The joint model is a plain ``nn.Linear`` stack, so it bypasses vLLM's quantized
layer framework. This module wraps the generation-tower MLP and, optionally, the
attention projections. The MLP wrapper shares one activation quantization
between gate and up and quantizes the SiLU product once for down; a standalone
linear wrapper covers ``add_qkv`` and ``to_add_out``. The BF16 modules stay as
the high-precision path; a per-tensor E4M3 copy of each weight and its scale
serve the FP8 path.

The default scope is the generation-tower MLP. It is bias-free, independent of
the fused QKV projection, and accounts for most of the generation tower's linear
work, so it is the lowest-risk place to introduce FP8.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FP8_MAX = 448.0
_OPS = None


def _vllm_ops():
    global _OPS
    if _OPS is None:
        from vllm import _custom_ops

        _OPS = _custom_ops
    return _OPS


def _quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (weight.abs().amax().clamp_min(1e-12) / FP8_MAX).float()
    return (weight / scale).to(torch.float8_e4m3fn), scale


class JointFp8Linear(nn.Module):
    """A BF16 reference linear plus a per-tensor FP8 shadow weight."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        if base.bias is not None:
            raise ValueError("FP8 joint linears require a bias-free nn.Linear")
        self.base = base
        weight_fp8, weight_scale = _quantize_weight(base.weight.detach())
        self.register_buffer("weight_fp8", weight_fp8, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.high_precision = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.high_precision:
            return self.base(hidden_states)
        ops = _vllm_ops()
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        quantized, scale = ops.scaled_fp8_quant(flat, use_per_token_if_dynamic=False)
        output = _vllm_ops().cutlass_scaled_mm(
            quantized, self.weight_fp8.t(), scale, self.weight_scale, hidden_states.dtype
        )
        return output.view(*original_shape[:-1], output.shape[-1])


class JointFp8MLP(nn.Module):
    """A BF16 SiLU MLP plus per-tensor FP8 copies of its three weights."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        for name in ("gate_proj", "up_proj", "down_proj"):
            linear = getattr(base, name)
            if not isinstance(linear, nn.Linear) or linear.bias is not None:
                raise ValueError(f"FP8 joint MLP requires a bias-free nn.Linear at {name}")
            weight_fp8, weight_scale = _quantize_weight(linear.weight.detach())
            self.register_buffer(f"{name}_weight_fp8", weight_fp8, persistent=False)
            self.register_buffer(f"{name}_weight_scale", weight_scale, persistent=False)
        self.high_precision = False

    def _linear_from_quantized(
        self, quantized: torch.Tensor, scale: torch.Tensor, name: str, dtype: torch.dtype
    ) -> torch.Tensor:
        weight = getattr(self, f"{name}_weight_fp8")
        weight_scale = getattr(self, f"{name}_weight_scale")
        return _vllm_ops().cutlass_scaled_mm(quantized, weight.t(), scale, weight_scale, dtype)

    def _quantize(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ops = _vllm_ops()
        flat = hidden.reshape(-1, hidden.shape[-1])
        return ops.scaled_fp8_quant(flat, use_per_token_if_dynamic=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.high_precision:
            return self.base(hidden_states)
        dtype = hidden_states.dtype
        quantized, scale = self._quantize(hidden_states)
        gate = self._linear_from_quantized(quantized, scale, "gate_proj", dtype)
        up = self._linear_from_quantized(quantized, scale, "up_proj", dtype)
        hidden = F.silu(gate.view(*hidden_states.shape[:-1], -1)) * up.view(*hidden_states.shape[:-1], -1)
        quantized, scale = self._quantize(hidden)
        down = self._linear_from_quantized(quantized, scale, "down_proj", dtype)
        return down.view(*hidden_states.shape[:-1], -1)


def _wrap_mlp(module: nn.Module, name: str) -> int:
    mlp = getattr(module, name)
    if isinstance(mlp, JointFp8MLP):
        return 0
    setattr(module, name, JointFp8MLP(mlp))
    return 1


def _wrap_linear(module: nn.Module, name: str) -> int:
    linear = getattr(module, name)
    if isinstance(linear, JointFp8Linear):
        return 0
    setattr(module, name, JointFp8Linear(linear))
    return 1


def quantize_joint_fp8(backbone: nn.Module, *, scope: set[str] | frozenset[str]) -> int:
    """Wrap the selected linear groups in every joint layer.

    ``scope`` may contain ``mlp``, ``attn``, ``und_mlp`` and ``und_attn``.
    """
    unknown = scope - {"mlp", "attn", "und_mlp", "und_attn"}
    if unknown:
        raise ValueError(f"unknown joint FP8 scope: {sorted(unknown)}")
    wrapped = 0
    for layer in backbone.layers:
        if "mlp" in scope:
            wrapped += _wrap_mlp(layer, "mlp_moe_gen")
        if "und_mlp" in scope:
            wrapped += _wrap_mlp(layer, "mlp")
        if "attn" in scope:
            wrapped += _wrap_linear(layer.self_attn, "add_qkv")
            wrapped += _wrap_linear(layer.self_attn, "to_add_out")
        if "und_attn" in scope:
            wrapped += _wrap_linear(layer.self_attn, "qkv")
            wrapped += _wrap_linear(layer.self_attn, "to_out")
    return wrapped


def set_joint_high_precision(backbone: nn.Module, high: bool) -> None:
    """Select the high path on every wrapped MLP or linear before a forward."""
    for module in backbone.modules():
        if isinstance(module, (JointFp8MLP, JointFp8Linear)):
            module.high_precision = bool(high)


def joint_fp8_module_count(backbone: nn.Module) -> int:
    return sum(isinstance(module, (JointFp8MLP, JointFp8Linear)) for module in backbone.modules())


__all__ = [
    "JointFp8Linear",
    "JointFp8MLP",
    "joint_fp8_module_count",
    "quantize_joint_fp8",
    "set_joint_high_precision",
]

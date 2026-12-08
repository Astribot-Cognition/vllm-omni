# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cosmos3 joint FP8 policy selected through ``quantization_config``.

The joint backbone is a plain ``nn.Linear`` stack rather than a set of vLLM
quantized layers, so the policy is applied by
``cosmos3_joint.fp8.quantize_joint_fp8`` after the weights load. This config
class only carries the policy: scope, activation scheme and the high-precision
step window. ``get_quant_method`` returns ``None`` so vLLM's layer quantizer
leaves the backbone untouched.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)

JOINT_FP8_SCOPES: dict[str, frozenset[str]] = {
    "gen_mlp": frozenset({"mlp"}),
    "gen_attn": frozenset({"attn"}),
    "gen_mlp_attn": frozenset({"mlp", "attn"}),
    "gen_mlp_und": frozenset({"mlp", "und_mlp"}),
    "all": frozenset({"mlp", "attn", "und_mlp", "und_attn"}),
}


class Cosmos3JointFp8Config(QuantizationConfig):
    """FP8 policy for the generation tower of the Cosmos3 joint backbone."""

    def __init__(
        self,
        scope: str = "gen_mlp",
        activation_scheme: str = "dynamic",
        first_steps: int | None = 1,
        last_steps: int | None = 1,
    ) -> None:
        super().__init__()
        if scope not in JOINT_FP8_SCOPES:
            raise ValueError(f"unsupported cosmos3_joint_fp8 scope: {scope!r}")
        if activation_scheme != "dynamic":
            raise ValueError("cosmos3_joint_fp8 supports activation_scheme='dynamic' only")
        for name, value in (("first_steps", first_steps), ("last_steps", last_steps)):
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise TypeError(f"cosmos3_joint_fp8.{name} must be a non-negative integer or None")
        self.scope = scope
        self.activation_scheme = activation_scheme
        self.first_steps = first_steps
        self.last_steps = last_steps

    @property
    def groups(self) -> frozenset[str]:
        return JOINT_FP8_SCOPES[self.scope]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Cosmos3JointFp8Config:
        config = dict(config)
        config.pop("method", None)
        config.pop("quant_method", None)
        return cls(**config)

    def get_name(self) -> str:
        return "cosmos3_joint_fp8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
        return None


__all__ = ["Cosmos3JointFp8Config", "JOINT_FP8_SCOPES"]

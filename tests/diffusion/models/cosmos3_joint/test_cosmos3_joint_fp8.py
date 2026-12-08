# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the joint FP8 MLP wrapper.

The FP8 path needs vLLM's CUDA kernels, so these tests pin the parts that can
run on CPU: the quantized weight buffers, the high-precision reference path,
and the module replacement. The low path runs on CUDA.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.cosmos3_joint.backbone import JointMLP
from vllm_omni.diffusion.models.cosmos3_joint.fp8 import (
    JointFp8Linear,
    JointFp8MLP,
    joint_fp8_module_count,
    quantize_joint_fp8,
    set_joint_high_precision,
)
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.cosmos3_joint_fp8_config import Cosmos3JointFp8Config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

HIDDEN = 16
INTERMEDIATE = 32


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.add_qkv = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
        self.to_add_out = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
        self.to_out = nn.Linear(HIDDEN, HIDDEN, bias=False)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp_moe_gen = JointMLP(HIDDEN, INTERMEDIATE)
        self.mlp = JointMLP(HIDDEN, INTERMEDIATE)
        self.self_attn = _Attention()


def _backbone() -> nn.Module:
    backbone = nn.Module()
    backbone.layers = nn.ModuleList([_Layer(), _Layer()])
    return backbone


def test_quantize_replaces_only_generation_mlps() -> None:
    backbone = _backbone()
    assert quantize_joint_fp8(backbone, scope={"mlp"}) == 2
    assert joint_fp8_module_count(backbone) == 2
    assert all(isinstance(layer.mlp_moe_gen, JointFp8MLP) for layer in backbone.layers)
    assert all(not isinstance(layer.mlp, JointFp8MLP) for layer in backbone.layers)


def test_include_und_wraps_both_towers() -> None:
    backbone = _backbone()
    assert quantize_joint_fp8(backbone, scope={"mlp", "und_mlp"}) == 4
    assert joint_fp8_module_count(backbone) == 4


def test_attention_scope_wraps_attention_linears() -> None:
    backbone = _backbone()
    reference = [layer.self_attn.add_qkv for layer in backbone.layers]
    assert quantize_joint_fp8(backbone, scope={"attn"}) == 4
    assert all(isinstance(layer.self_attn.add_qkv, JointFp8Linear) for layer in backbone.layers)
    assert all(isinstance(layer.self_attn.to_add_out, JointFp8Linear) for layer in backbone.layers)
    set_joint_high_precision(backbone, True)
    hidden = torch.randn(2, 3, HIDDEN)
    for layer, original in zip(backbone.layers, reference, strict=True):
        assert torch.equal(layer.self_attn.add_qkv(hidden), original(hidden))


def test_high_path_matches_the_bf16_reference() -> None:
    torch.manual_seed(0)
    backbone = _backbone()
    reference = [layer.mlp_moe_gen for layer in backbone.layers]
    quantize_joint_fp8(backbone, scope={"mlp"})
    set_joint_high_precision(backbone, True)
    hidden = torch.randn(2, 3, HIDDEN)
    for layer, original in zip(backbone.layers, reference, strict=True):
        expected = original(hidden)
        assert torch.equal(layer.mlp_moe_gen(hidden), expected)


def test_quantized_buffers_are_not_persistent() -> None:
    backbone = _backbone()
    quantize_joint_fp8(backbone, scope={"mlp"})
    mlp = backbone.layers[0].mlp_moe_gen
    assert mlp.gate_proj_weight_fp8.dtype is torch.float8_e4m3fn
    assert mlp.gate_proj_weight_scale.numel() == 1
    assert not any("weight_fp8" in key for key in mlp.state_dict())


def test_standard_quantization_config_defaults() -> None:
    config = build_quant_config("cosmos3_joint_fp8")
    assert isinstance(config, Cosmos3JointFp8Config)
    assert config.get_name() == "cosmos3_joint_fp8"
    assert config.scope == "gen_mlp"
    assert config.groups == {"mlp"}
    assert config.activation_scheme == "dynamic"
    assert config.first_steps == 1
    assert config.last_steps == 1


def test_standard_quantization_config_mapping() -> None:
    config = build_quant_config(
        {
            "method": "cosmos3_joint_fp8",
            "scope": "gen_mlp_attn",
            "activation_scheme": "dynamic",
            "first_steps": 0,
            "last_steps": 0,
        }
    )
    assert isinstance(config, Cosmos3JointFp8Config)
    assert config.groups == {"mlp", "attn"}
    assert config.first_steps == 0
    assert config.last_steps == 0
    assert config.get_quant_method(nn.Linear(HIDDEN, HIDDEN), "linear") is None


def test_standard_quantization_config_rejects_unknown_scope() -> None:
    with pytest.raises(ValueError, match="scope"):
        build_quant_config({"method": "cosmos3_joint_fp8", "scope": "gen_only_missing"})


def test_standard_quantization_config_rejects_static_activation() -> None:
    with pytest.raises(ValueError, match="activation_scheme"):
        build_quant_config({"method": "cosmos3_joint_fp8", "activation_scheme": "static"})

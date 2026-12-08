# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA integration test for the joint attention QK norm + RoPE path."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.backbone import (
    JointAttention,
    JointBackboneConfig,
    _apply_rope,
    _fused_qk_rope_table,
    _gqa_attention,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cuda, pytest.mark.diffusion]


def test_fused_qk_norm_rope_matches_eager_attention() -> None:
    torch.manual_seed(0)
    config = JointBackboneConfig(
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=256,
        latent_channel=4,
        latent_patch_size=2,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        rope_axes_dim=(24, 20, 20),
    )
    attention = JointAttention(config).to(device="cuda", dtype=torch.bfloat16).eval()
    hidden = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
    cos_half = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    sin_half = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)

    with torch.no_grad():
        fused, _, _ = attention.und(hidden, cos, sin, _fused_qk_rope_table(cos, sin))

        qkv = attention.qkv(hidden)
        query, key, value = qkv.split([4 * 128, 2 * 128, 2 * 128], dim=-1)
        query = _apply_rope(attention.norm_q(query.view(1, 8, 4, 128)), cos, sin)
        key = _apply_rope(attention.norm_k(key.view(1, 8, 2, 128)), cos, sin)
        value = value.view(1, 8, 2, 128)
        eager = attention.to_out(_gqa_attention(query, key, value, causal=True))

    torch.testing.assert_close(fused, eager, atol=2e-2, rtol=2e-2)


def test_fused_qk_norm_rope_gen_matches_eager_attention_batch2() -> None:
    torch.manual_seed(1)
    config = JointBackboneConfig(
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=256,
        latent_channel=4,
        latent_patch_size=2,
        rms_norm_eps=1e-6,
        rope_theta=5_000_000.0,
        rope_axes_dim=(24, 20, 20),
    )
    attention = JointAttention(config).to(device="cuda", dtype=torch.bfloat16).eval()
    batch, length, cached_len = 2, 8, 4
    hidden = torch.randn(batch, length, 256, device="cuda", dtype=torch.bfloat16)
    cos_half = torch.randn(batch, length, 64, device="cuda", dtype=torch.bfloat16)
    sin_half = torch.randn(batch, length, 64, device="cuda", dtype=torch.bfloat16)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)
    cached_key = torch.randn(batch, cached_len, 2, 128, device="cuda", dtype=torch.bfloat16)
    cached_value = torch.randn(batch, cached_len, 2, 128, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        fused = attention.gen(hidden, cos, sin, cached_key, cached_value, rope_table=_fused_qk_rope_table(cos, sin))

        qkv = attention.add_qkv(hidden)
        query, key, value = qkv.split([4 * 128, 2 * 128, 2 * 128], dim=-1)
        query = _apply_rope(attention.norm_added_q(query.view(batch, length, 4, 128)), cos, sin)
        key = _apply_rope(attention.norm_added_k(key.view(batch, length, 2, 128)), cos, sin)
        value = value.view(batch, length, 2, 128)
        eager = attention.to_add_out(
            _gqa_attention(
                query,
                torch.cat([cached_key, key], dim=1),
                torch.cat([cached_value, value], dim=1),
                causal=False,
            )
        )

    torch.testing.assert_close(fused, eager, atol=2e-2, rtol=2e-2)

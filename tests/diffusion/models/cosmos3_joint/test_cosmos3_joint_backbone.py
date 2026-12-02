# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the joint understanding tower."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.backbone import (
    Cosmos3JointUndBackbone,
    JointBackboneConfig,
    JointRotaryEmbedding,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

TINY_CONFIG = JointBackboneConfig(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    intermediate_size=64,
    latent_channel=4,
    latent_patch_size=2,
    rms_norm_eps=1e-6,
    rope_theta=5_000_000.0,
    rope_axes_dim=(2, 1, 1),
)


def test_rotary_frequencies_stay_fp32() -> None:
    """Casting the tower must not round the rope frequencies.

    The reference keeps them fp32: a bf16 frequency drifts with the position
    index and changes the decoded attention output.
    """
    module = Cosmos3JointUndBackbone(TINY_CONFIG).to(torch.bfloat16)
    frequencies = module.rotary.inv_freq
    assert frequencies.dtype is torch.float32
    expected = 1.0 / (TINY_CONFIG.rope_theta ** (torch.arange(0, TINY_CONFIG.head_dim, 2).float() / TINY_CONFIG.head_dim))
    assert torch.equal(frequencies, expected.to(torch.float32))


def test_rotary_shape_and_first_position() -> None:
    rotary = JointRotaryEmbedding(TINY_CONFIG.head_dim, TINY_CONFIG.rope_theta, TINY_CONFIG.rope_axes_dim)
    position_ids = torch.arange(6).repeat(3, 1)
    cos, sin = rotary(position_ids, torch.float32)
    assert cos.shape == (6, TINY_CONFIG.head_dim)
    assert sin.shape == (6, TINY_CONFIG.head_dim)
    assert torch.allclose(cos[0], torch.ones(TINY_CONFIG.head_dim))
    assert torch.allclose(sin[0], torch.zeros(TINY_CONFIG.head_dim))


def test_patchify_packs_channels_innermost() -> None:
    """``(h_sub, w_sub, channel)`` per token, with the channel varying fastest."""
    module = Cosmos3JointUndBackbone(TINY_CONFIG)
    latent = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, 1, 2, 2)
    patches = module.patchify(latent)
    assert patches.shape == (1, 4 * 2 * 2)
    # Single token: (h0,w0,c0..c3), (h0,w1,c0..c3), (h1,w0,...), (h1,w1,...)
    assert torch.equal(patches[0], torch.tensor([0.0, 4.0, 8.0, 12.0, 1.0, 5.0, 9.0, 13.0,
                                                 2.0, 6.0, 10.0, 14.0, 3.0, 7.0, 11.0, 15.0]))


def test_forward_returns_und_hidden() -> None:
    module = Cosmos3JointUndBackbone(TINY_CONFIG).eval()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 2, 2)
    input_ids = torch.zeros(5, dtype=torch.long)
    position_ids = torch.zeros(3, 1 + 5, dtype=torch.long)
    with torch.no_grad():
        hidden = module(latent, input_ids, position_ids)
    assert hidden.shape == (1 + 5, TINY_CONFIG.hidden_size)

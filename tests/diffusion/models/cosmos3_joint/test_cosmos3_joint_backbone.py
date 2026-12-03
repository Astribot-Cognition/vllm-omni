# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the joint backbone: understanding and generation towers."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.backbone import (
    Cosmos3JointBackbone,
    JointBackboneConfig,
    JointRotaryEmbedding,
    _fuse_projection_weights,
    _gqa_attention,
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


def _tiny_model() -> Cosmos3JointBackbone:
    model = Cosmos3JointBackbone(TINY_CONFIG).eval()
    model.embed_tokens = torch.nn.Embedding(16, TINY_CONFIG.hidden_size)
    return model


def test_rotary_frequencies_stay_fp32() -> None:
    """Casting the tower must not round the rope frequencies.

    The reference keeps them fp32: a bf16 frequency drifts with the position
    index and changes the decoded attention output.
    """
    module = Cosmos3JointBackbone(TINY_CONFIG).to(torch.bfloat16)
    frequencies = module.rotary.inv_freq
    assert frequencies.dtype is torch.float32
    expected = 1.0 / (
        TINY_CONFIG.rope_theta ** (torch.arange(0, TINY_CONFIG.head_dim, 2).float() / TINY_CONFIG.head_dim)
    )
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
    module = Cosmos3JointBackbone(TINY_CONFIG)
    latent = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, 1, 2, 2)
    patches = module.patchify(latent)
    assert patches.shape == (1, 1, 4 * 2 * 2)
    assert torch.equal(
        patches[0, 0],
        torch.tensor([0.0, 4.0, 8.0, 12.0, 1.0, 5.0, 9.0, 13.0, 2.0, 6.0, 10.0, 14.0, 3.0, 7.0, 11.0, 15.0]),
    )


def test_patchify_unpatchify_round_trip() -> None:
    module = _tiny_model()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 4, 4)
    patches = module.patchify(latent)
    assert torch.allclose(module.unpatchify(patches, grid=(2, 2)), latent)


def test_forward_und_returns_caches() -> None:
    module = _tiny_model()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 4, 4)
    input_ids = torch.zeros(5, dtype=torch.long)
    position_ids = torch.zeros(1, 3, 4 + 5, dtype=torch.long)
    with torch.no_grad():
        state = module.forward_und(latent, input_ids.unsqueeze(0), position_ids)
    assert state.hidden.shape == (1, 4 + 5, TINY_CONFIG.hidden_size)
    assert state.vision.shape == (1, 4, TINY_CONFIG.hidden_size)
    assert len(state.caches) == TINY_CONFIG.num_hidden_layers
    key, value = state.caches[0]
    assert key.shape == (1, 4 + 5, TINY_CONFIG.num_key_value_heads, TINY_CONFIG.head_dim)
    assert value.shape == key.shape


def test_forward_gen_returns_latent_velocity() -> None:
    module = _tiny_model()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 4, 4)
    input_ids = torch.zeros(5, dtype=torch.long)
    position_ids = torch.zeros(1, 3, 4 + 5, dtype=torch.long)
    gen_positions = torch.zeros(1, 3, 4 + 4, dtype=torch.long)
    with torch.no_grad():
        state = module.forward_und(latent, input_ids.unsqueeze(0), position_ids)
        velocity = module.forward_gen(latent, 0.5, state, gen_positions)
    assert velocity.shape == latent.shape
    assert torch.isfinite(velocity).all()


def test_forward_gen_rejects_wrong_gen_positions() -> None:
    module = _tiny_model()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 4, 4)
    position_ids = torch.zeros(1, 3, 9, dtype=torch.long)
    with torch.no_grad():
        state = module.forward_und(latent, torch.zeros(1, 5, dtype=torch.long), position_ids)
        with pytest.raises(ValueError):
            module.forward_gen(latent, 0.5, state, torch.zeros(1, 3, 3, dtype=torch.long))


def test_attention_mask_hides_padded_keys() -> None:
    """A masked key must not contribute, exactly like the reference pad mask."""
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, 3, 2, 8, generator=generator)
    key = torch.randn(1, 6, 2, 8, generator=generator)
    value = torch.randn(1, 6, 2, 8, generator=generator)
    mask = torch.ones(1, 1, 1, 6, dtype=torch.bool)
    mask[..., 3:] = False
    masked = _gqa_attention(query, key, value, causal=False, attn_mask=mask)
    cropped = _gqa_attention(query, key[:, :3], value[:, :3], causal=False)
    assert torch.allclose(masked, cropped, atol=1e-6)


def test_forward_gen_accepts_padding_mask() -> None:
    module = _tiny_model()
    latent = torch.randn(1, TINY_CONFIG.latent_channel, 1, 4, 4)
    position_ids = torch.zeros(1, 3, 9, dtype=torch.long)
    gen_positions = torch.zeros(1, 3, 8, dtype=torch.long)
    mask = torch.ones(1, 1, 1, 17, dtype=torch.bool)
    mask[..., 5:7] = False
    with torch.no_grad():
        state = module.forward_und(latent, torch.zeros(1, 5, dtype=torch.long), position_ids)
        velocity = module.forward_gen(latent, 0.5, state, gen_positions, attention_mask=mask)
    assert velocity.shape == latent.shape
    assert torch.isfinite(velocity).all()


def test_fusion_concatenates_q_k_v_in_order() -> None:
    state = {
        "layers.0.self_attn.to_q.weight": torch.full((4, 2), 1.0),
        "layers.0.self_attn.to_k.weight": torch.full((2, 2), 2.0),
        "layers.0.self_attn.to_v.weight": torch.full((2, 2), 3.0),
    }
    fused = _fuse_projection_weights(state)
    assert set(fused) == {"layers.0.self_attn.qkv.weight"}
    assert torch.equal(
        fused["layers.0.self_attn.qkv.weight"][:, 0], torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    )


def test_fusion_rejects_a_partial_projection_set() -> None:
    state = {
        "layers.0.self_attn.to_q.weight": torch.zeros(4, 2),
        "layers.0.self_attn.to_k.weight": torch.zeros(2, 2),
    }
    with pytest.raises(ValueError, match="missing"):
        _fuse_projection_weights(state)

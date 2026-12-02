# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the four-block edit pack."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.packing import (
    TEMPORAL_MODALITY_MARGIN,
    edit_pack,
    fit_tokens,
    text_mrope_ids,
    vision_mrope_ids,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

GRID = (1, 12, 20)
VISION = 240


def test_vision_positions_restart_spatially() -> None:
    ids, next_offset = vision_mrope_ids(GRID, 0)
    assert ids.shape == (3, VISION)
    assert int(ids[0].max()) == 0
    assert int(ids[1].min()) == 0 and int(ids[1].max()) == 11
    assert int(ids[2].min()) == 0 and int(ids[2].max()) == 19
    assert next_offset == 20  # ceil(max temporal position) + 1


def test_text_positions_advance_all_axes() -> None:
    ids, next_offset = text_mrope_ids(5, 7)
    assert torch.equal(ids, torch.full((3, 5), 0) + torch.arange(7, 12))
    assert next_offset == 12  # text advances the timeline by its length


def test_edit_pack_layout_and_mask() -> None:
    pack = edit_pack([1, 2, 3], grid=GRID, text_max=10, pad_token_id=0)
    assert pack.vision_tokens == VISION
    assert pack.und_len == VISION + 10
    assert pack.sequence_length == VISION + 10 + 2 * VISION
    assert pack.position_ids.shape == (3, pack.sequence_length)
    assert pack.input_ids.shape == (10,)
    assert int(pack.input_ids[num := 5]) == 0
    assert pack.attention_mask is not None
    assert int((~pack.attention_mask).sum()) == 10 - 3
    assert bool(pack.attention_mask[..., VISION : VISION + 3].all())
    assert not bool(pack.attention_mask[..., VISION + 3 : VISION + 10].any())


def test_edit_pack_offsets_use_real_length() -> None:
    """The media blocks start after the *real* text length, not the padded one."""
    short = edit_pack([1, 2, 3], grid=GRID, text_max=10, pad_token_id=0)
    long = edit_pack([1, 2, 3, 4, 5], grid=GRID, text_max=10, pad_token_id=0)
    clean_start = VISION + 10
    source_offset = 20
    assert int(short.position_ids[0, clean_start]) == source_offset + 3 + TEMPORAL_MODALITY_MARGIN
    assert int(long.position_ids[0, clean_start]) == source_offset + 5 + TEMPORAL_MODALITY_MARGIN


def test_fit_tokens_keeps_both_ends() -> None:
    tokens = list(range(100))
    trimmed = fit_tokens(tokens, 40)
    assert len(trimmed) == 40
    assert trimmed[:24] == tokens[:24]
    assert trimmed[-16:] == tokens[-16:]
    assert fit_tokens(tokens, 200) == tokens

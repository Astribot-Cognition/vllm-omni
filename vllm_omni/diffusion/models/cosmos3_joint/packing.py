# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint edit packing: the four-block sequence the towers consume.

The joint sequence is ``[source vision | text | clean source vision | noisy
target vision]``. The understanding tower reads the first two blocks (causal),
the generation tower reads the last two (cross-attending to the understanding
K/V).

Block positions follow the training recipe:

* source vision starts at temporal 0 and advances the timeline by its grid,
* text continues from there, one increment per padded slot,
* the clean block starts at ``source_offset + real_text_len + margin``,
* the target block reuses the clean block's start (they share a timeline slot
  and differ only by the timestep embedding).

With ``text_max`` set, text is right-padded to a fixed length; the padding keeps
the published mRoPE layout (vision starts after the *real* text length) and adds
a generation-path key mask that hides the padded slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

# Modality margin the reference adds between the text block and the media blocks.
TEMPORAL_MODALITY_MARGIN = 15000


def vision_mrope_ids(
    grid: tuple[int, int, int],
    temporal_offset: int,
) -> tuple[torch.Tensor, int]:
    """``[3, T*H*W]`` mRoPE ids for one vision block, plus the next temporal offset.

    The spatial axes restart at 0 for every block; only the temporal axis carries
    the offset.
    """
    grid_t, grid_h, grid_w = grid
    positions = grid_h * grid_w
    time_index = (
        torch.arange(grid_t, dtype=torch.long).view(-1, 1).expand(-1, positions).flatten()
        + int(temporal_offset)
    )
    height_index = torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    width_index = torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
    ids = torch.stack([time_index, height_index, width_index], dim=0)
    return ids, int(ids.max()) + 1


def text_mrope_ids(length: int, temporal_offset: int, *, float_positions: bool = False) -> tuple[torch.Tensor, int]:
    """``[3, length]`` mRoPE ids for text; all three axes advance together."""
    if float_positions:
        ids = torch.arange(length, dtype=torch.float32) + float(temporal_offset)
    else:
        ids = torch.arange(length, dtype=torch.long) + int(temporal_offset)
    return ids.unsqueeze(0).expand(3, -1).contiguous(), temporal_offset + length


@dataclass
class EditPack:
    """The tensors one edit request feeds to the backbone."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    text_indexes: torch.Tensor
    und_len: int
    sequence_length: int
    vision_tokens: int
    real_text_length: int
    extras: dict[str, int] = field(default_factory=dict)


def fit_tokens(tokens: list[int], text_max: int | None) -> list[int]:
    """Trim an over-long prompt the way the reference does.

    The task template and the trailing instruction are kept: everything after
    ``text_max - suffix`` is dropped from the middle. A prompt that already fits
    is returned unchanged.
    """
    if text_max is None or len(tokens) <= text_max:
        return tokens
    suffix = min(16, text_max)
    return tokens[: text_max - suffix] + tokens[-suffix:]


def edit_pack(
    input_ids: list[int],
    *,
    grid: tuple[int, int, int],
    text_max: int | None,
    pad_token_id: int,
    device: torch.device | str = "cpu",
    temporal_modality_margin: int = TEMPORAL_MODALITY_MARGIN,
) -> EditPack:
    """Build the four-block pack for one edit request.

    ``input_ids`` are the tokenizer's ids for the (already trimmed) prompt;
    ``grid`` is the latent patch grid ``(1, H/patch, W/patch)`` of one vision
    block.
    """
    real_text_length = len(input_ids)
    if text_max is not None:
        if text_max <= 0:
            raise ValueError(f"text_max must be positive, got {text_max}")
        if real_text_length > text_max:
            raise ValueError(f"text length {real_text_length} exceeds text_max={text_max}; trim before packing")
        padded = list(input_ids) + [int(pad_token_id)] * (text_max - real_text_length)
    else:
        padded = list(input_ids)

    vision_tokens = math.prod(grid)
    source_positions, offset = vision_mrope_ids(grid, 0)
    text_positions, _ = text_mrope_ids(len(padded), offset, float_positions=False)
    clean_positions, offset = vision_mrope_ids(grid, offset + real_text_length + temporal_modality_margin)
    target_positions, _ = vision_mrope_ids(grid, offset)

    und_len = vision_tokens + len(padded)
    sequence_length = und_len + 2 * vision_tokens
    position_ids = torch.cat([source_positions, text_positions, clean_positions, target_positions], dim=1).to(device)

    mask = None
    if text_max is not None:
        mask = torch.ones(1, 1, 1, sequence_length, device=device, dtype=torch.bool)
        mask[..., vision_tokens + real_text_length : und_len] = False

    return EditPack(
        input_ids=torch.tensor(padded, device=device, dtype=torch.long),
        position_ids=position_ids,
        attention_mask=mask,
        text_indexes=torch.arange(vision_tokens, und_len, device=device),
        und_len=und_len,
        sequence_length=sequence_length,
        vision_tokens=vision_tokens,
        real_text_length=real_text_length,
    )


__all__ = [
    "TEMPORAL_MODALITY_MARGIN",
    "EditPack",
    "edit_pack",
    "fit_tokens",
    "text_mrope_ids",
    "vision_mrope_ids",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract tests for the joint readout heads.

These cover the parts that must not drift from the LumoWorld training recipe:
the head contract, the ``cat(und, gen)`` token layout, the fp32 loading the
reference run uses, and the served payload.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.models.cosmos3_joint.readout import (
    NATIVE_V3_READOUT_REVISION,
    ReadoutConfig,
    ReadoutHeads,
    decode_readouts,
    load_readout_component,
    readout_payload,
    token_layout,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

RECIPE = {
    "revision": NATIVE_V3_READOUT_REVISION,
    "features": "both",
    "hidden_dim": 32,
    "layers": 2,
    "attention_heads": 4,
    "box_slots": 2,
    "waypoint_steps": 10,
    "box_presence": True,
    "queries_per_task": 2,
}
TOKEN_DIM = 16
TOKEN_SECONDS = "diffusion_pytorch_model.safetensors"


def write_component(root: Path, *, recipe: dict | None = None, token_dim: int = TOKEN_DIM) -> ReadoutHeads:
    """Write a synthetic export component and return the heads it was built from."""
    component = root / "readout"
    component.mkdir(parents=True)
    (component / "config.json").write_text(json.dumps(recipe or RECIPE))
    heads = ReadoutHeads(ReadoutConfig.from_dict(recipe or RECIPE), token_dim).to(torch.float32)
    save_file(heads.state_dict(), str(component / TOKEN_SECONDS))
    return heads


def test_config_round_trip(tmp_path: Path) -> None:
    write_component(tmp_path)
    config = ReadoutConfig.from_path(tmp_path / "readout" / "config.json")
    assert config.revision == NATIVE_V3_READOUT_REVISION
    assert config.features == "both"
    assert config.box_outputs == 5


def test_unsupported_revision_is_rejected(tmp_path: Path) -> None:
    component = tmp_path / "readout"
    component.mkdir()
    (component / "config.json").write_text(json.dumps({**RECIPE, "revision": "some-other-revision"}))
    with pytest.raises(ValueError, match="unsupported readout revision"):
        ReadoutConfig.from_path(component / "config.json")


def test_token_layout_covers_both_towers() -> None:
    vision_grid, text_len = (12, 20), 160
    segments, xy = token_layout(vision_grid, text_len, torch.device("cpu"))
    vision_tokens = vision_grid[0] * vision_grid[1]
    assert segments.numel() == 3 * vision_tokens + text_len
    assert xy.shape == (segments.numel(), 2)
    assert int((segments == 0).sum()) == vision_tokens
    assert int((segments == 1).sum()) == text_len
    assert torch.all(xy[vision_tokens : vision_tokens + text_len] == 0)
    assert torch.allclose(xy[0], torch.tensor([0.5 / vision_grid[1], 0.5 / vision_grid[0]]))


def test_decode_accepts_unbatched_hidden() -> None:
    config = ReadoutConfig.from_dict(RECIPE)
    heads = ReadoutHeads(config, TOKEN_DIM).to(torch.float32)
    vision_tokens = 12 * 20
    boxes, waypoints = decode_readouts(
        config,
        heads.box_head,
        heads.waypoint_head,
        und_hidden=torch.randn(vision_tokens + 160, TOKEN_DIM),
        gen_hidden=torch.randn(2 * vision_tokens, TOKEN_DIM),
        vision_grid=(12, 20),
        text_len=160,
    )
    assert boxes.shape == (1, 2, 5)
    assert waypoints.shape == (1, 2, 10, 2)
    assert torch.all((waypoints >= 0) & (waypoints <= 1))


def test_loader_keeps_fp32(tmp_path: Path) -> None:
    source = write_component(tmp_path)
    heads, config = load_readout_component(tmp_path, TOKEN_DIM)
    assert config.revision == NATIVE_V3_READOUT_REVISION
    for name, parameter in heads.named_parameters():
        assert parameter.dtype is torch.float32, name
    for name, tensor in source.state_dict().items():
        assert torch.equal(tensor, heads.state_dict()[name]), name


def test_loader_rejects_incomplete_component(tmp_path: Path) -> None:
    source = write_component(tmp_path)
    state = {name: tensor for name, tensor in source.state_dict().items() if "box_head" not in name}
    save_file(state, str(tmp_path / "readout" / TOKEN_SECONDS))
    with pytest.raises(ValueError, match="readout component does not match the head contract"):
        load_readout_component(tmp_path, TOKEN_DIM)


def test_payload_reports_both_slots() -> None:
    config = ReadoutConfig.from_dict(RECIPE)
    payload = readout_payload(
        config,
        torch.tensor([[[0.4, 0.1, 0.2, 0.3, 0.4], [-0.4, 0.5, 0.6, 0.7, 0.8]]]),
        torch.full((1, 2, 10, 2), 0.5),
    )
    assert payload["coordinate_space"] == "normalized_content_xy"
    assert sorted(payload["boxes"]) == ["pick", "place"]
    assert sorted(payload["waypoints"]) == ["left", "right"]
    assert payload["boxes"]["place"]["score"] > payload["boxes"]["pick"]["score"]
    assert len(payload["waypoints"]["left"]) == 10

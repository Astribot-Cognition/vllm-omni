# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA equivalence tests for the joint FP8 linear wrappers."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.backbone import JointMLP
from vllm_omni.diffusion.models.cosmos3_joint.fp8 import JointFp8Linear, JointFp8MLP

pytestmark = [pytest.mark.core_model, pytest.mark.cuda, pytest.mark.diffusion]

HIDDEN = 512
INTERMEDIATE = 1024


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    cosine = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    # Per-tensor E4M3 rounds both weights and activations; this guards the
    # wrapper's numerics rather than claiming bitwise equality with BF16.
    assert relative < 0.08
    assert cosine > 0.995


def test_fp8_mlp_matches_bf16() -> None:
    torch.manual_seed(0)
    base = JointMLP(HIDDEN, INTERMEDIATE).to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(1, 480, HIDDEN, device="cuda", dtype=torch.bfloat16)
    expected = base(hidden)

    fp8 = JointFp8MLP(base)
    actual = fp8(hidden)

    _assert_close(actual, expected)


def test_fp8_linear_matches_bf16() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False).to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(480, HIDDEN, device="cuda", dtype=torch.bfloat16)
    expected = base(hidden)

    fp8 = JointFp8Linear(base)
    actual = fp8(hidden)

    _assert_close(actual, expected)

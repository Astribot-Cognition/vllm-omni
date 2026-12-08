# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA equivalence test for the joint RMSNorm fused path."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.cosmos3_joint.backbone import JointRMSNorm

pytestmark = [pytest.mark.core_model, pytest.mark.cuda, pytest.mark.diffusion]


@pytest.mark.parametrize("shape", [(2, 3, 4, 128), (2, 3, 4096)])
def test_cuda_rms_norm_matches_native(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    module = JointRMSNorm(shape[-1], eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    fused = module(hidden)
    native = module.forward_native(hidden)
    # BF16 RMSNorm is bit-exact on H100, but 1e-2/1e-2 is the repository's
    # common fused-kernel tolerance and leaves room for reduction-order drift.
    torch.testing.assert_close(fused, native, atol=1e-2, rtol=1e-2)

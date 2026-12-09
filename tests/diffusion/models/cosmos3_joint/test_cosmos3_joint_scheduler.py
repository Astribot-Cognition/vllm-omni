# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parity tests for the precomputed Cosmos3 joint UniPC scheduler."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from diffusers import UniPCMultistepScheduler

from vllm_omni.diffusion.models.cosmos3_joint.scheduler import Cosmos3UniPCScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _config() -> dict:
    return {
        "_class_name": "UniPCMultistepScheduler",
        "_diffusers_version": "0.37.1",
        "beta_end": 0.02,
        "beta_schedule": "linear",
        "beta_start": 0.0001,
        "disable_corrector": [],
        "final_sigmas_type": "zero",
        "flow_shift": 1.0,
        "lower_order_final": True,
        "num_train_timesteps": 1000,
        "predict_x0": True,
        "prediction_type": "flow_prediction",
        "solver_order": 2,
        "solver_type": "bh2",
        "timestep_spacing": "linspace",
        "use_flow_sigmas": True,
    }


def _make_schedulers(steps: int):
    sigmas = np.linspace(1 - 1 / 1000, 0.0, steps + 1)[:-1]
    base = UniPCMultistepScheduler.from_config(_config())
    fast = Cosmos3UniPCScheduler.from_config(_config())
    base.set_timesteps(steps, device="cpu", sigmas=sigmas)
    fast.set_timesteps(steps, device="cpu", sigmas=sigmas)
    return base, fast


@torch.no_grad()
def test_precomputed_path_matches_diffusers_for_twelve_steps():
    base, fast = _make_schedulers(12)
    torch.manual_seed(0)
    sample = torch.randn(2, 4, 3, 4, 5)
    base_sample = sample.clone()
    fast_sample = sample.clone()

    for step in base.timesteps:
        velocity = torch.randn_like(sample)
        base_sample = base.step(velocity, step, base_sample, return_dict=False)[0]
        fast_sample = fast.step(velocity, step, fast_sample, return_dict=False)[0]

    torch.testing.assert_close(base_sample, fast_sample, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_precomputed_path_matches_diffusers_for_one_step():
    base, fast = _make_schedulers(1)
    torch.manual_seed(1)
    sample = torch.randn(2, 4, 3, 4, 5)
    velocity = torch.randn_like(sample)

    base_sample = base.step(velocity, base.timesteps[0], sample.clone(), return_dict=False)[0]
    fast_sample = fast.step(velocity, fast.timesteps[0], sample.clone(), return_dict=False)[0]

    torch.testing.assert_close(base_sample, fast_sample, rtol=1e-5, atol=1e-6)

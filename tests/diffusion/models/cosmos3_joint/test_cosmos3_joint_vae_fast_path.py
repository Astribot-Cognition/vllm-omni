# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VAE fast-path selection tests for the Cosmos3 joint wrapper."""

from __future__ import annotations

import pytest

import vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath as fastpath
from vllm_omni.diffusion.models.cosmos3_joint.vae import JointWanVAE

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_lossless_with_cuda_graph_raises():
    vae = object.__new__(JointWanVAE)

    with pytest.raises(RuntimeError, match="cannot be combined with diffusion_use_graph"):
        vae.install_fast_path(level="lossless", cuda_graph=True)


def test_off_is_a_noop_with_cuda_graph():
    vae = object.__new__(JointWanVAE)

    vae.install_fast_path(level="off", cuda_graph=True)


def test_unknown_level_raises():
    vae = object.__new__(JointWanVAE)

    with pytest.raises(ValueError, match="unsupported vae_fast_path"):
        vae.install_fast_path(level="unknown", cuda_graph=False)


def _bare_vae():
    vae = object.__new__(JointWanVAE)
    vae.vae = object()
    return vae


def test_channels_last_installs_decoder_fast_path(monkeypatch):
    calls = []
    monkeypatch.setattr(fastpath, "install_wan_vae_fastpath", lambda vae, level: calls.append(level))

    _bare_vae().install_fast_path(level="channels_last", cuda_graph=True)

    assert calls == ["channels_last"]


def test_lossless_without_cuda_graph_installs_decoder_fast_path(monkeypatch):
    calls = []
    monkeypatch.setattr(fastpath, "install_wan_vae_fastpath", lambda vae, level: calls.append(level))

    _bare_vae().install_fast_path(level="lossless", cuda_graph=False)

    assert calls == ["lossless"]


def test_off_does_not_install(monkeypatch):
    calls = []
    monkeypatch.setattr(fastpath, "install_wan_vae_fastpath", lambda vae, level: calls.append(level))

    _bare_vae().install_fast_path(level="off", cuda_graph=False)

    assert calls == []

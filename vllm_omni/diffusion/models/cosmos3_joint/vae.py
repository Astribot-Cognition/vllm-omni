# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan VAE wrapper with the joint model's dtype boundaries.

The VAE weights are bf16 and only the VAE sees bf16: the denoising loop runs in
fp32, so ``encode`` hands back a fp32 latent (whose values carry bf16 precision)
and ``decode`` denormalises in fp32 before casting into the decoder. Doing the
denormalisation in bf16 would stack a second round-off on top of the weights.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def _world_group_ready() -> bool:
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        return get_world_group() is not None
    except Exception:
        return False


class JointWanVAE(nn.Module):
    """Latent encode/decode for the joint model's trained Wan VAE."""

    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae
        config = vae.config
        # Match the reference: the statistics are materialised in the VAE dtype on
        # the CPU, and the reciprocal is taken there too. Computing it later on the
        # GPU rounds the reciprocal differently and shifts the latent by a ulp.
        dtype = next(vae.parameters()).dtype
        mean = torch.tensor(config.latents_mean, dtype=dtype)
        inv_std = 1.0 / torch.tensor(config.latents_std, dtype=dtype)
        self.register_buffer("latents_mean", mean, persistent=False)
        self.register_buffer("latents_inv_std", inv_std, persistent=False)

    @classmethod
    def from_export(
        cls,
        model_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> JointWanVAE:
        from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
            DistributedAutoencoderKLWan,
            OmniAutoencoderKLWan,
        )

        # The distributed wrapper needs an initialised world group; offline
        # scripts and tests run without one and use the plain module instead.
        vae_cls = DistributedAutoencoderKLWan if _world_group_ready() else OmniAutoencoderKLWan
        vae = vae_cls.from_pretrained(str(model_path), subfolder="vae", torch_dtype=dtype)
        vae.to(device=device, dtype=dtype)
        vae.eval()
        wrapper = cls(vae).to(device)
        return wrapper

    def _prepare(self, noise: torch.Tensor) -> torch.Tensor:
        # Denormalise in the latent's own (fp32) dtype; the decoder then gets the
        # VAE dtype.
        std = (1.0 / self.latents_inv_std.float()).reshape(1, -1, 1, 1, 1)
        mean = self.latents_mean.float().reshape(1, -1, 1, 1, 1)
        return (noise.float() * std + mean).to(next(self.vae.parameters()).dtype)

    def install_fast_path(self, *, level: str, cuda_graph: bool) -> None:
        """Install the decoder fast path on the wrapped VAE.

        ``lossless`` performs a bitwise padding probe with a host
        synchronization, so it is incompatible with CUDA graph capture. A
        graph profile must use ``channels_last`` or ``off``.
        """
        if level == "off":
            return
        if level == "lossless" and cuda_graph:
            raise RuntimeError(
                "vae_fast_path='lossless' cannot be combined with diffusion_use_graph=True: "
                "the lossless decoder performs a synchronizing bitwise padding probe, "
                "which makes CUDA graph capture fail. Use vae_fast_path='channels_last' "
                "or disable diffusion_use_graph."
            )
        if level not in ("lossless", "channels_last"):
            raise ValueError(f"unsupported vae_fast_path: {level!r}")
        from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install_wan_vae_fastpath

        install_wan_vae_fastpath(self.vae, level=level)

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """``[1, 3, 1, H, W]`` in ``[-1, 1]`` → fp32 latent ``[1, C, 1, H/16, W/16]``."""
        dtype = next(self.vae.parameters()).dtype
        inputs = pixels.to(device=next(self.vae.parameters()).device, dtype=dtype)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            posterior = self.vae.encode(inputs, return_dict=True)
            latent_dist = getattr(posterior, "latent_dist", posterior)
            mode = getattr(latent_dist, "mode", None)
            raw = mode() if callable(mode) else latent_dist
            mean = self.latents_mean.reshape(1, -1, 1, 1, 1)
            inv_std = self.latents_inv_std.reshape(1, -1, 1, 1, 1)
            standardised = (raw - mean) * inv_std
        return standardised.float()

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """fp32 latent → ``[1, 3, H, W]`` pixels in ``[0, 1]`` (first frame only)."""
        denormalised = self._prepare(latent.float())
        with torch.autocast(device_type=denormalised.device.type, enabled=False):
            pixels = self.vae.decode(denormalised, return_dict=False)[0]
        if pixels.shape[2] != 1:
            raise ValueError(f"the joint model decodes a single frame, got {pixels.shape[2]}")
        return (pixels[:, :, 0].float() / 2 + 0.5).clamp(0, 1)


__all__ = ["JointWanVAE"]

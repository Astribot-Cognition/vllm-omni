# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint Cosmos3-Nano inference pipeline: goal image, readouts and latents.

The pipeline owns the whole edit path: VAE encode, prompt tokenization, the
four-block pack, the understanding pass, the 35-step CFG loop on the generation
tower, VAE decode, and the readout heads.

It is deliberately narrow. There is no video, sound, action, transfer or
policy path, no tensor/sequence parallelism and no request batching: one request
runs one edit at the native 640x384 canvas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from vllm_omni.diffusion.models.cosmos3_joint.backbone import (
    Cosmos3JointBackbone,
    JointBackboneConfig,
    is_joint_key,
    load_joint_weights,
)
from vllm_omni.diffusion.models.cosmos3_joint.packing import EditPack, edit_pack, fit_tokens
from vllm_omni.diffusion.models.cosmos3_joint.vae import JointWanVAE
from vllm_omni.diffusion.models.cosmos3_joint.readout import (
    ReadoutConfig,
    ReadoutHeads,
    decode_readouts,
    load_readout_component,
    readout_payload,
)

# The served canvas. Its content region, the resize and the final crop belong to
# the caller: the client builds this canvas and crops the reply back to the
# content, so the server never resamples.
CANVAS_WIDTH = 640
CANVAS_HEIGHT = 384
DEFAULT_STEPS = 35
DEFAULT_GUIDANCE = 2.5
EDIT_FLOW_SHIFT = 5.0

SYSTEM_PROMPT_IMAGE = "You are a helpful assistant who will generate images from a give prompt."
IMAGE_RESOLUTION_TEMPLATE = "This image is of {height}x{width} resolution."
INVERSE_IMAGE_RESOLUTION_TEMPLATE = "This image is not of {height}x{width} resolution."


def _append_template(text: str, addition: str) -> str:
    text = text.rstrip(".")
    return f"{text}. {addition}" if text else addition


def tokenize_prompt(
    text_tokenizer: Any, prompt: str, *, negative: bool = False, height: int = CANVAS_HEIGHT, width: int = CANVAS_WIDTH
) -> list[int]:
    """Tokenize one prompt exactly like the reference backend.

    The resolution template is appended (inverse for the negative branch), the
    chat template adds the system message, and the sequence ends with the
    tokenizer's EOS plus the vision-start token.
    """
    template = INVERSE_IMAGE_RESOLUTION_TEMPLATE if negative else IMAGE_RESOLUTION_TEMPLATE
    text = _append_template(prompt, template.format(height=height, width=width))
    conversations = [
        {"role": "system", "content": SYSTEM_PROMPT_IMAGE},
        {"role": "user", "content": text},
    ]
    encoding = text_tokenizer.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True, add_vision_id=False, return_dict=True
    )
    return list(encoding.input_ids) + [text_tokenizer.eos_token_id, text_tokenizer.convert_tokens_to_ids("<|vision_start|>")]


def read_export_state(model_path: str | Path, predicate) -> dict[str, torch.Tensor]:
    """Read the selected tensors from an export's transformer shards."""
    transformer = Path(model_path) / "transformer"
    index = json.loads(next(transformer.glob("*.index.json")).read_text())
    wanted: dict[str, list[str]] = {}
    for name, shard in index["weight_map"].items():
        if predicate(name):
            wanted.setdefault(shard, []).append(name)
    state: dict[str, torch.Tensor] = {}
    for shard, names in wanted.items():
        with safe_open(str(transformer / shard), framework="pt", device="cpu") as handle:
            for name in names:
                state[name] = handle.get_tensor(name)
    return state


class Cosmos3JointPipeline:
    """Goal-image edit, readout and latent output for a joint checkpoint export."""

    def __init__(self, model_path: str | Path, *, device: torch.device | str = "cuda"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.config = JointBackboneConfig.from_path(self.model_path / "transformer" / "config.json")
        # Build on the CPU: constructing on the device would materialise every
        # parameter in fp32 before the bf16 cast.
        self.backbone = Cosmos3JointBackbone(self.config)
        load_joint_weights(self.backbone, read_export_state(self.model_path, is_joint_key), dtype=torch.bfloat16)
        self.backbone.to(self.device)
        self.readout: ReadoutHeads
        self.readout_config: ReadoutConfig
        self.readout, self.readout_config = load_readout_component(
            self.model_path, self.config.hidden_size, device=self.device
        )
        self.vae = JointWanVAE.from_export(self.model_path, device=self.device, dtype=torch.bfloat16)

    # -- canvas -----------------------------------------------------------------
    @torch.no_grad()
    def encode_canvas(self, pixels: torch.Tensor) -> torch.Tensor:
        """Canvas pixels in ``[-1, 1]`` → fp32 latent for the sampling loop."""
        return self.vae.encode(pixels)

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Latent → canvas pixels in ``[0, 1]``; the caller crops the content."""
        return self.vae.decode(latent)

    # -- pack -------------------------------------------------------------------
    def pack(self, input_ids: list[int], *, text_max: int | None, pad_token_id: int) -> EditPack:
        grid = (1, CANVAS_HEIGHT // 32, CANVAS_WIDTH // 32)
        return edit_pack(
            fit_tokens(input_ids, text_max),
            grid=grid,
            text_max=text_max,
            pad_token_id=pad_token_id,
            device=self.device,
        )

    # -- core -------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        *,
        latent: torch.Tensor,
        positive: EditPack,
        negative: EditPack,
        generator: torch.Generator,
        steps: int = DEFAULT_STEPS,
        guidance: float = DEFAULT_GUIDANCE,
        scheduler: Any,
    ) -> torch.Tensor:
        """Run the CFG loop and return the denoised latent."""
        positive_state = self.backbone.forward_und(latent, positive.input_ids, positive.position_ids[:, : positive.und_len])
        negative_state = self.backbone.forward_und(latent, negative.input_ids, negative.position_ids[:, : negative.und_len])
        positive_gen = positive.position_ids[:, positive.und_len :]
        negative_gen = negative.position_ids[:, negative.und_len :]
        sample = torch.randn(latent.shape, device=self.device, dtype=torch.float32, generator=generator)
        import numpy as np

        sigmas = np.linspace(1 - 1 / scheduler.config.num_train_timesteps, 0.0, steps + 1)[:-1]
        scheduler.set_timesteps(steps, device=self.device, sigmas=sigmas)
        for timestep in scheduler.timesteps:
            sigma = (timestep / 1000).reshape(1)
            conditional = self.backbone.forward_gen(
                sample,
                sigma,
                positive_state,
                positive_gen,
                attention_mask=positive.attention_mask,
            )
            unconditional = self.backbone.forward_gen(
                sample,
                sigma,
                negative_state,
                negative_gen,
                attention_mask=negative.attention_mask,
            )
            velocity = unconditional.float() + guidance * (conditional.float() - unconditional.float())
            sample = scheduler.step(velocity, timestep, sample, return_dict=False)[0]
        return sample

    @torch.no_grad()
    def readout_from_step(
        self,
        und_hidden: torch.Tensor,
        gen_hidden: torch.Tensor,
        positive: EditPack,
    ) -> dict[str, Any]:
        """Decode the box/waypoint payload from the first conditional step."""
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            boxes, waypoints = decode_readouts(
                self.readout_config,
                self.readout.box_head,
                self.readout.waypoint_head,
                und_hidden=und_hidden,
                gen_hidden=gen_hidden,
                vision_grid=(self.backbone.grid[0], self.backbone.grid[1]),
                text_len=positive.und_len - positive.vision_tokens,
                padding_mask=None
                if positive.attention_mask is None
                else ~positive.attention_mask.reshape(1, -1).bool(),
            )
        return readout_payload(self.readout_config, boxes, waypoints)


__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "DEFAULT_GUIDANCE",
    "DEFAULT_STEPS",
    "EDIT_FLOW_SHIFT",
    "Cosmos3JointPipeline",
    "tokenize_prompt",
]

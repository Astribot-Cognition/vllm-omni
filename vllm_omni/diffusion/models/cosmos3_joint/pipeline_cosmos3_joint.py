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

import numpy as np
import torch
from torch import nn
from diffusers import UniPCMultistepScheduler
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer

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


class Cosmos3JointPipeline(nn.Module):
    """Goal-image edit, readout and latent output for a joint checkpoint export."""

    supports_request_batch = False
    support_image_input = True
    _dit_modules = ["backbone"]
    _vae_modules = ["vae"]

    def __init__(
        self,
        *,
        od_config: Any = None,
        prefix: str = "",
        model_path: str | Path | None = None,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.od_config = od_config
        model = model_path if model_path is not None else getattr(od_config, "model", None)
        if model is None:
            raise ValueError("Cosmos3JointPipeline needs od_config.model or an explicit model_path")
        self.model_path = Path(model)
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
        self.text_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), subfolder="text_tokenizer")
        self.scheduler_config = json.loads((self.model_path / "scheduler" / "scheduler_config.json").read_text())
        self.pad_token_id = (
            self.text_tokenizer.pad_token_id
            if self.text_tokenizer.pad_token_id is not None
            else self.text_tokenizer.eos_token_id
        )

    def load_weights(self, weights: Any) -> set[str]:
        """Report the parameter names ``__init__`` already loaded from the export.

        The components read their own shards (transformer shards for the
        backbone, the readout component, the VAE) instead of going through
        ``weights_sources``, so there is nothing left to stream. The engine still
        validates that every parameter is accounted for, hence the full key set.
        """
        for _ in weights:
            pass
        return set(self.state_dict().keys())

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
        capture_readout: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Run the CFG loop and return the denoised latent.

        With ``capture_readout`` the first conditional step also hands back the
        readout payload: the heads decode the understanding hidden and the first
        generation hidden, which the loop already computes.
        """
        positive_state = self.backbone.forward_und(latent, positive.input_ids, positive.position_ids[:, : positive.und_len])
        negative_state = self.backbone.forward_und(latent, negative.input_ids, negative.position_ids[:, : negative.und_len])
        positive_gen = positive.position_ids[:, positive.und_len :]
        negative_gen = negative.position_ids[:, negative.und_len :]
        sample = torch.randn(latent.shape, device=self.device, dtype=torch.float32, generator=generator)
        sigmas = np.linspace(1 - 1 / scheduler.config.num_train_timesteps, 0.0, steps + 1)[:-1]
        scheduler.set_timesteps(steps, device=self.device, sigmas=sigmas)
        readout: dict[str, Any] | None = None
        for step, timestep in enumerate(scheduler.timesteps):
            sigma = (timestep / 1000).reshape(1)
            want_hidden = capture_readout and step == 0
            conditional, generation_hidden = self.backbone.forward_gen(
                sample,
                sigma,
                positive_state,
                positive_gen,
                attention_mask=positive.attention_mask,
                return_hidden=want_hidden,
            ) if want_hidden else (
                self.backbone.forward_gen(
                    sample,
                    sigma,
                    positive_state,
                    positive_gen,
                    attention_mask=positive.attention_mask,
                ),
                None,
            )
            if want_hidden:
                readout = self.readout_from_step(positive_state.hidden, generation_hidden, positive)
            unconditional = self.backbone.forward_gen(
                sample,
                sigma,
                negative_state,
                negative_gen,
                attention_mask=negative.attention_mask,
            )
            velocity = unconditional.float() + guidance * (conditional.float() - unconditional.float())
            sample = scheduler.step(velocity, timestep, sample, return_dict=False)[0]
        if capture_readout:
            return sample, readout or {}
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


    # -- serving ----------------------------------------------------------------
    @torch.no_grad()
    def forward(self, req: Any) -> Any:
        """Run one request batch; every prompt must carry the served canvas."""
        from vllm_omni.diffusion.data import DiffusionOutput

        images = []
        readouts = []
        for prompt, sampling in zip(req.prompts, req.sampling_params_list, strict=False):
            additional = prompt.get("additional_information") or {}
            canvas = additional.get("preprocessed_image")
            if canvas is None:
                # The engine's startup warmup and its capability probes run the
                # pipeline without an image; there is nothing to denoise.
                continue
            if tuple(canvas.shape[-2:]) != (CANVAS_HEIGHT, CANVAS_WIDTH):
                raise ValueError(
                    f"the joint pipeline serves the {CANVAS_WIDTH}x{CANVAS_HEIGHT} canvas; got "
                    f"{int(canvas.shape[-1])}x{int(canvas.shape[-2])}"
                )
            pixels = canvas.to(self.device) / 127.5 - 1
            text = str(prompt.get("prompt", ""))
            seed = int(getattr(sampling, "seed", 0) or 0)
            steps = int(getattr(sampling, "num_inference_steps", 0) or DEFAULT_STEPS)
            extra = getattr(sampling, "extra_args", None) or {}
            readout_seed = extra.get("readout_seed")
            guidance = float(
                extra.get("guidance_scale")
                or getattr(sampling, "guidance_scale", 0.0)
                or getattr(sampling, "true_cfg_scale", 0.0)
                or DEFAULT_GUIDANCE
            )
            text_max = int(additional.get("text_max") or 160)
            positive = self.pack(
                tokenize_prompt(self.text_tokenizer, text), text_max=text_max, pad_token_id=self.pad_token_id
            )
            negative = self.pack(
                tokenize_prompt(self.text_tokenizer, "", negative=True),
                text_max=text_max,
                pad_token_id=self.pad_token_id,
            )
            latent = self.encode_canvas(pixels)
            scheduler = UniPCMultistepScheduler.from_config(
                self.scheduler_config, flow_shift=EDIT_FLOW_SHIFT, use_karras_sigmas=False
            )
            # The heads were trained on their own noise draw. Reusing the goal
            # noise when the caller passes no readout seed keeps the readout free
            # (the first generation step already runs); a distinct seed costs one
            # extra generation forward.
            reused = readout_seed is None or int(readout_seed) == seed
            generated = self.generate(
                latent=latent,
                positive=positive,
                negative=negative,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                steps=steps,
                guidance=guidance,
                scheduler=scheduler,
                capture_readout=reused,
            )
            if reused:
                final, payload = generated
            else:
                final = generated
                state = self.backbone.forward_und(
                    latent, positive.input_ids, positive.position_ids[:, : positive.und_len]
                )
                sigma0 = (scheduler.timesteps[0] / 1000).reshape(1).to(self.device)
                readout_noise = torch.randn(
                    latent.shape,
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(int(readout_seed)),
                )
                _, generation_hidden = self.backbone.forward_gen(
                    readout_noise,
                    sigma0,
                    state,
                    positive.position_ids[:, positive.und_len :],
                    attention_mask=positive.attention_mask,
                    return_hidden=True,
                )
                payload = self.readout_from_step(state.hidden, generation_hidden, positive)
            images.append(self.decode_latent(final))
            readouts.append(payload)
        if not images:
            return DiffusionOutput(output=None)
        # The served contract decodes one sample per request, so the payload is
        # the sample's mapping, not a list.
        return DiffusionOutput(
            output={
                "payload": {"image": torch.cat(images)},
                "metadata": {"readouts": readouts[0] if len(readouts) == 1 else readouts},
            }
        )


def _canvas_tensor(image: Any) -> torch.Tensor:
    """PIL canvas → ``[1, 3, 1, H, W]`` pixel values in ``[0, 255]``; no resampling."""
    if isinstance(image, torch.Tensor):
        return image.float()
    if isinstance(image, str):
        image = Image.open(image)
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    # Keep the pixel values; the normalisation runs on the device in forward() so
    # it rounds exactly like the training forward.
    return torch.from_numpy(array).permute(2, 0, 1)[None, :, None]


def get_cosmos3_joint_pre_process_func(od_config: Any):
    """Turn the request's canvas into the tensor the pipeline consumes."""

    def pre_process_func(request: Any) -> Any:
        """Attach the canvas tensor when the request carries a reference image.

        Requests without one are left untouched: the engine sends such requests
        through the same hook (startup probes, capability checks) and the
        pipeline rejects them later with a precise message.
        """
        prompt = request.prompt
        if not isinstance(prompt, dict):
            return request
        image = prompt.get("multi_modal_data", {}).get("image")
        if image is None:
            return request
        if isinstance(image, list):
            image = image[0]
        if isinstance(image, Image.Image) and image.size != (CANVAS_WIDTH, CANVAS_HEIGHT):
            # The engine's startup warmup feeds a 512x512 placeholder. The served
            # canvas is fixed and never resampled, so let the warmup through
            # without a canvas instead of running the model on wrong geometry.
            if str(prompt.get("prompt", "")) == "dummy run":
                return request
            raise ValueError(
                f"the joint pipeline serves the {CANVAS_WIDTH}x{CANVAS_HEIGHT} canvas; got "
                f"{image.size[0]}x{image.size[1]}"
            )
        prompt.setdefault("additional_information", {})["preprocessed_image"] = _canvas_tensor(image)
        return request

    return pre_process_func


def get_cosmos3_joint_post_process_func(od_config: Any):
    """Canvas tensor → PIL image; cropping the content stays with the caller."""

    def post_process_func(output: Any, **_: Any) -> dict[str, Any]:
        data = output.output if hasattr(output, "output") else output
        payload = data.get("payload", data) if isinstance(data, dict) else {"image": data}
        metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
        images = payload["image"] if isinstance(payload, dict) else payload
        if images.ndim == 5:
            images = images[:, :, 0]
        rendered = [
            Image.fromarray(
                (frame.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
            )
            for frame in images
        ]
        return {"payload": {"image": rendered}, "metadata": metadata}

    return post_process_func


__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "DEFAULT_GUIDANCE",
    "DEFAULT_STEPS",
    "EDIT_FLOW_SHIFT",
    "Cosmos3JointPipeline",
    "tokenize_prompt",
]

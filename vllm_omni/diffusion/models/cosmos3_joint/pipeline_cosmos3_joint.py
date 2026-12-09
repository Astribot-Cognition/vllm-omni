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
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer

from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin, _get_cfg_world_size_or_one
from vllm_omni.diffusion.distributed.parallel_state import get_classifier_free_guidance_rank
from vllm_omni.diffusion.graph import (
    build_denoise_graph_runner,
    build_fixed_graph_runner,
    release_denoise_graphs_after_denoise,
)
from vllm_omni.diffusion.models.cosmos3_joint.backbone import (
    Cosmos3JointBackbone,
    JointBackboneConfig,
    UndState,
    is_joint_key,
    load_joint_weights,
)
from vllm_omni.diffusion.models.cosmos3_joint.fp8 import (
    quantize_joint_fp8,
    set_joint_high_precision,
)
from vllm_omni.diffusion.models.cosmos3_joint.packing import EditPack, edit_pack, fit_tokens
from vllm_omni.diffusion.models.cosmos3_joint.scheduler import Cosmos3UniPCScheduler
from vllm_omni.diffusion.models.cosmos3_joint.readout import (
    ReadoutConfig,
    ReadoutHeads,
    decode_readouts,
    load_readout_component,
    readout_payload,
)
from vllm_omni.diffusion.models.cosmos3_joint.vae import JointWanVAE
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.cosmos3_joint_fp8_config import Cosmos3JointFp8Config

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
    return list(encoding.input_ids) + [
        text_tokenizer.eos_token_id,
        text_tokenizer.convert_tokens_to_ids("<|vision_start|>"),
    ]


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


class Cosmos3JointPipeline(nn.Module, CFGParallelMixin):
    """Goal-image edit, readout and latent output for a joint checkpoint export."""

    supports_request_batch = True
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
        quant_config = build_quant_config(getattr(od_config, "quantization_config", None))
        if quant_config is not None and not isinstance(quant_config, Cosmos3JointFp8Config):
            raise ValueError("Cosmos3 joint requires quantization_config method='cosmos3_joint_fp8'")
        self._joint_fp8 = quant_config
        self._joint_fp8_modules = 0
        if self._joint_fp8 is not None:
            self._joint_fp8_modules = quantize_joint_fp8(self.backbone, scope=self._joint_fp8.groups)
            logger.info(
                "joint FP8 enabled: %d modules, scope=%s, activation_scheme=%s",
                self._joint_fp8_modules,
                self._joint_fp8.scope,
                self._joint_fp8.activation_scheme,
            )
        self.readout: ReadoutHeads
        self.readout_config: ReadoutConfig
        self.readout, self.readout_config = load_readout_component(
            self.model_path, self.config.hidden_size, device=self.device
        )
        self.vae = JointWanVAE.from_export(self.model_path, device=self.device, dtype=torch.bfloat16)
        if od_config is not None:
            self.vae.install_fast_path(
                level=getattr(od_config, "vae_fast_path", "lossless"),
                cuda_graph=bool(getattr(od_config, "diffusion_use_graph", False))
                and not bool(getattr(od_config, "enforce_eager", False)),
            )
        self.text_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), subfolder="text_tokenizer")
        self.scheduler_config = json.loads((self.model_path / "scheduler" / "scheduler_config.json").read_text())
        self.pad_token_id = (
            self.text_tokenizer.pad_token_id
            if self.text_tokenizer.pad_token_id is not None
            else self.text_tokenizer.eos_token_id
        )

        self._denoise_graph_runner = (
            build_denoise_graph_runner(od_config, self._predict_noise_graph, "Cosmos3 joint DiT")
            if od_config is not None
            else None
        )
        self._vae_encode_graph_runner = (
            build_fixed_graph_runner(od_config, self._encode_canvas_graph, "Cosmos3 joint VAE encode")
            if od_config is not None
            else None
        )
        self._vae_decode_graph_runner = (
            build_fixed_graph_runner(od_config, self._decode_latent_graph, "Cosmos3 joint VAE decode")
            if od_config is not None
            else None
        )
        self._readout_graph_runner = (
            build_fixed_graph_runner(
                od_config,
                self._readout_graph_forward,
                "Cosmos3 joint readout",
                capture_agreement=False,
            )
            if od_config is not None
            else None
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
    def _encode_canvas_graph(self, *, pixels: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(pixels)

    def _decode_latent_graph(self, *, latent: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latent)

    @torch.no_grad()
    def encode_canvas(self, pixels: torch.Tensor) -> torch.Tensor:
        """Canvas pixels in ``[-1, 1]`` → fp32 latent for the sampling loop."""
        if self._vae_encode_graph_runner is None:
            return self.vae.encode(pixels)
        return self._vae_encode_graph_runner(pixels=pixels)

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Latent → canvas pixels in ``[0, 1]``; the caller crops the content."""
        if self._vae_decode_graph_runner is None:
            return self.vae.decode(latent)
        return self._vae_decode_graph_runner(latent=latent)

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

    def readout_from_step(
        self,
        und_hidden: torch.Tensor,
        gen_hidden: torch.Tensor,
        positive: EditPack,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Decode one sample's box/waypoint payload from its first conditional step."""
        if attention_mask is None:
            attention_mask = positive.attention_mask
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            boxes, waypoints = decode_readouts(
                self.readout_config,
                self.readout.box_head,
                self.readout.waypoint_head,
                und_hidden=und_hidden,
                gen_hidden=gen_hidden,
                vision_grid=(self.backbone.grid[0], self.backbone.grid[1]),
                text_len=positive.und_len - positive.vision_tokens,
                padding_mask=None if attention_mask is None else ~attention_mask.reshape(1, -1).bool(),
            )
        return readout_payload(self.readout_config, boxes, waypoints)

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
        """Run one single-sample CFG loop; offline callers use this entry point."""
        seed = int(generator.initial_seed())
        final, payloads = self.generate_batch(
            latent=latent,
            positive=positive,
            negative=negative,
            seeds=[seed],
            readout_seeds=[None],
            steps=steps,
            guidance=torch.tensor([guidance], device=self.device, dtype=torch.float32).reshape(1, 1, 1, 1, 1),
            scheduler=scheduler,
        )
        if capture_readout:
            return final, payloads[0]
        return final

    def predict_noise(self, **kwargs: Any) -> torch.Tensor:
        """One CFG branch's velocity prediction; the mixin supplies the branch kwargs."""
        if "state" not in kwargs:
            raise TypeError("Cosmos3 joint predict_noise requires the understanding state; the CFG mixin supplies it")
        high_precision = bool(kwargs.pop("high_precision", False))
        if self._joint_fp8_modules:
            set_joint_high_precision(self.backbone, high_precision)
        if self._denoise_graph_runner is None:
            return self._predict_noise_eager(**kwargs)
        # A graph's keyword arguments may hold tensors, containers and
        # tensor-free dataclasses only, so the understanding state is flattened
        # into its tensors and rebuilt inside the captured forward.
        state = kwargs.pop("state")
        return self._denoise_graph_runner(
            state_hidden=state.hidden,
            state_vision=state.vision,
            state_caches=state.caches,
            high_precision=high_precision,
            **kwargs,
        )

    def _predict_noise_graph(
        self, *, state_hidden, state_vision, state_caches, high_precision: bool = False, **kwargs: Any
    ) -> torch.Tensor:
        del high_precision
        return self.backbone.forward_gen(
            state=UndState(hidden=state_hidden, vision=state_vision, caches=state_caches), **kwargs
        )

    def _predict_noise_eager(self, **kwargs: Any) -> torch.Tensor:
        return self.backbone.forward_gen(**kwargs)

    def combine_cfg_noise(
        self,
        positive_noise_pred: Any,
        negative_noise_pred: Any,
        true_cfg_scale: float,
        cfg_normalize: bool = False,
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Standard CFG, combined in fp32 as the reference does."""

        def to_fp32(value: Any) -> Any:
            if isinstance(value, tuple):
                return tuple(item.float() for item in value)
            if isinstance(value, list):
                return [item.float() for item in value]
            return value.float()

        return super().combine_cfg_noise(
            to_fp32(positive_noise_pred),
            to_fp32(negative_noise_pred),
            true_cfg_scale,
            cfg_normalize,
            **({} if kwargs is None else {"kwargs": kwargs}),
        )

    def generate_batch(
        self,
        *,
        latent: torch.Tensor,
        positive: EditPack,
        negative: EditPack,
        seeds: list[int],
        readout_seeds: list[int | None],
        steps: int,
        guidance: torch.Tensor,
        scheduler: Any,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Denoise ``[B, ...]`` latents with per-request noise and decode the heads.

        Each sample draws its own noise from its request seed, the CFG weight is
        per request, and the readout pass repeats the first sigma with the
        readout seed so the heads see their own draw.
        """
        # Each CFG rank runs one branch; the mixin gathers the pair every step.
        cfg_size = _get_cfg_world_size_or_one()
        cfg_rank = get_classifier_free_guidance_rank() if cfg_size > 1 else 0
        scale = float(guidance.reshape(-1)[0])
        do_true_cfg = scale != 1.0
        # Without CFG every rank only needs the conditional branch.
        runs_positive = cfg_size == 1 or cfg_rank == 0 or not do_true_cfg
        positive_state = None
        negative_state = None
        if runs_positive:
            positive_state = self.backbone.forward_und(
                latent, positive.input_ids, positive.position_ids[:, :, : positive.und_len]
            )
        if cfg_size == 1 or not runs_positive:
            negative_state = self.backbone.forward_und(
                latent, negative.input_ids, negative.position_ids[:, :, : negative.und_len]
            )
        positive_gen = positive.position_ids[:, :, positive.und_len :]
        negative_gen = negative.position_ids[:, :, negative.und_len :]
        sample = torch.cat(
            [
                torch.randn(
                    (1, *latent.shape[1:]),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(seed),
                )
                for seed in seeds
            ],
            dim=0,
        )
        sigmas = np.linspace(1 - 1 / scheduler.config.num_train_timesteps, 0.0, steps + 1)[:-1]
        scheduler.set_timesteps(steps, device=self.device, sigmas=sigmas)
        for step_index, timestep in enumerate(scheduler.timesteps):
            sigma = (timestep / 1000).reshape(1)
            first_steps = 1 if steps <= 10 else 3
            last_steps = 1 if steps <= 10 else 3
            if self._joint_fp8 is not None:
                if self._joint_fp8.first_steps is not None:
                    first_steps = self._joint_fp8.first_steps
                if self._joint_fp8.last_steps is not None:
                    last_steps = self._joint_fp8.last_steps
            high_precision = step_index < first_steps or step_index >= steps - last_steps
            precision_kwargs = {"high_precision": high_precision} if self._joint_fp8_modules else {}
            velocity = self.predict_noise_maybe_with_cfg(
                do_true_cfg,
                scale,
                {
                    "noisy_latent": sample,
                    "sigma": sigma,
                    "state": positive_state,
                    "position_ids": positive_gen,
                    "attention_mask": positive.attention_mask,
                    **precision_kwargs,
                },
                {
                    "noisy_latent": sample,
                    "sigma": sigma,
                    "state": negative_state,
                    "position_ids": negative_gen,
                    "attention_mask": negative.attention_mask,
                    **precision_kwargs,
                },
                cfg_normalize=False,
            )
            sample = scheduler.step(velocity, timestep, sample, return_dict=False)[0]
        if not runs_positive:
            return sample, [{} for _ in seeds]
        payloads = self._readouts_for_batch(
            latent=latent,
            positive=positive,
            positive_state=positive_state,
            positive_gen=positive_gen,
            seeds=seeds,
            readout_seeds=readout_seeds,
            sigma0=(scheduler.timesteps[0] / 1000).reshape(1),
        )
        return sample, payloads

    def _readout_graph_forward(
        self,
        *,
        noise: torch.Tensor,
        sigma0: torch.Tensor,
        state_hidden: torch.Tensor,
        state_vision: torch.Tensor,
        state_caches: list[tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        # Graph kwargs must contain tensor leaves; UndState is rebuilt here.
        _, generation_hidden = self.backbone.forward_gen(
            noise,
            sigma0,
            UndState(hidden=state_hidden, vision=state_vision, caches=state_caches),
            position_ids,
            attention_mask=attention_mask,
            return_hidden=True,
        )
        return generation_hidden

    def _readouts_for_batch(
        self,
        *,
        latent: torch.Tensor,
        positive: EditPack,
        positive_state: UndState,
        positive_gen: torch.Tensor,
        seeds: list[int],
        readout_seeds: list[int | None],
        sigma0: torch.Tensor,
    ) -> list[dict[str, Any]]:
        noise = torch.cat(
            [
                torch.randn(
                    (1, *latent.shape[1:]),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(
                        seed if readout_seed is None else int(readout_seed)
                    ),
                )
                for seed, readout_seed in zip(seeds, readout_seeds, strict=True)
            ],
            dim=0,
        )
        if self._joint_fp8_modules:
            set_joint_high_precision(self.backbone, True)
        readout_kwargs = {
            "noise": noise,
            "sigma0": sigma0,
            "state_hidden": positive_state.hidden,
            "state_vision": positive_state.vision,
            "state_caches": positive_state.caches,
            "position_ids": positive_gen,
            "attention_mask": positive.attention_mask,
        }
        if self._readout_graph_runner is None:
            generation_hidden = self._readout_graph_forward(**readout_kwargs)
        else:
            generation_hidden = self._readout_graph_runner(**readout_kwargs)
        payloads: list[dict[str, Any]] = []
        for index in range(latent.shape[0]):
            mask = None if positive.attention_mask is None else positive.attention_mask[index : index + 1]
            payloads.append(
                self.readout_from_step(
                    positive_state.hidden[index : index + 1], generation_hidden[index : index + 1], positive, mask
                )
            )
        return payloads

    @torch.no_grad()
    def forward(self, req: Any) -> Any:
        """Run the scheduled request batch as one forward.

        Every request is an edit with the same canvas, sequence layout and step
        count, so the batch is a plain stack: one VAE encode, one understanding
        pass per branch, one sampling loop and one decode. A batch whose
        requests disagree on the step count falls back to one batch per request.
        """
        from vllm_omni.diffusion.data import DiffusionOutput

        items = []
        for prompt, sampling in zip(req.prompts, req.sampling_params_list, strict=False):
            additional = prompt.get("additional_information") or {}
            canvas = additional.get("preprocessed_image")
            if canvas is None:
                # The engine's startup warmup and capability probes carry no image.
                continue
            if tuple(canvas.shape[-2:]) != (CANVAS_HEIGHT, CANVAS_WIDTH):
                raise ValueError(
                    f"the joint pipeline serves the {CANVAS_WIDTH}x{CANVAS_HEIGHT} canvas; got "
                    f"{int(canvas.shape[-1])}x{int(canvas.shape[-2])}"
                )
            items.append((prompt, sampling, canvas))
        if not items:
            return DiffusionOutput(output=None)

        step_counts = {int(getattr(sampling, "num_inference_steps", 0) or DEFAULT_STEPS) for _, sampling, _ in items}
        # CFG parallelism needs one scale for the whole wave; the batch mixes
        # otherwise fall back to one request per forward.
        scales = {
            float(
                (getattr(sampling, "extra_args", None) or {}).get("guidance_scale")
                or getattr(sampling, "guidance_scale", 0.0)
                or getattr(sampling, "true_cfg_scale", 0.0)
                or DEFAULT_GUIDANCE
            )
            for _, sampling, _ in items
        }
        if len(step_counts) > 1 or len(scales) > 1:
            outputs = [self._run_batch([item])[0] for item in items]
            return outputs

        outputs = self._run_batch(items)
        return outputs[0] if len(outputs) == 1 else outputs

    def _run_batch(self, items: list[tuple[Any, Any, torch.Tensor]]) -> list[Any]:
        from vllm_omni.diffusion.data import DiffusionOutput

        batch = len(items)
        pixels = torch.cat([canvas.to(self.device) for _, _, canvas in items], dim=0) / 127.5 - 1
        latents = self.encode_canvas(pixels)

        positive_packs, negative_packs = [], []
        seeds, readout_seeds, guidances = [], [], []
        for prompt, sampling, _ in items:
            text = str(prompt.get("prompt", ""))
            text_max = int((prompt.get("additional_information") or {}).get("text_max") or 160)
            positive_packs.append(
                self.pack(tokenize_prompt(self.text_tokenizer, text), text_max=text_max, pad_token_id=self.pad_token_id)
            )
            negative_packs.append(
                self.pack(
                    tokenize_prompt(self.text_tokenizer, "", negative=True),
                    text_max=text_max,
                    pad_token_id=self.pad_token_id,
                )
            )
            extra = getattr(sampling, "extra_args", None) or {}
            seeds.append(int(getattr(sampling, "seed", 0) or 0))
            readout_seeds.append(extra.get("readout_seed"))
            guidances.append(
                float(
                    extra.get("guidance_scale")
                    or getattr(sampling, "guidance_scale", 0.0)
                    or getattr(sampling, "true_cfg_scale", 0.0)
                    or DEFAULT_GUIDANCE
                )
            )

        positive = _stack_packs(positive_packs)
        negative = _stack_packs(negative_packs)
        guidance = torch.tensor(guidances, device=self.device, dtype=torch.float32).reshape(batch, 1, 1, 1, 1)
        steps = int(getattr(items[0][1], "num_inference_steps", 0) or DEFAULT_STEPS)
        logger.info("joint batch: %d request(s) in one forward, steps=%d", batch, steps)
        scheduler = Cosmos3UniPCScheduler.from_config(
            self.scheduler_config, flow_shift=EDIT_FLOW_SHIFT, use_karras_sigmas=False
        )
        final, payloads = self.generate_batch(
            latent=latents,
            positive=positive,
            negative=negative,
            seeds=seeds,
            readout_seeds=readout_seeds,
            steps=steps,
            guidance=guidance,
            scheduler=scheduler,
        )
        images = self.decode_latent(final)
        release_denoise_graphs_after_denoise(self.od_config, self._denoise_graph_runner)
        return [
            DiffusionOutput(
                output={"payload": {"image": images[index : index + 1]}, "metadata": {"readouts": payloads[index]}}
            )
            for index in range(batch)
        ]


def _stack_packs(packs: list[EditPack]) -> EditPack:
    """Stack per-request packs into one batched pack.

    Every request packs to the same canvas and ``text_max``, so the four blocks
    line up and the batch is a plain stack along a new leading dimension.
    """
    first = packs[0]
    for pack in packs[1:]:
        if (pack.und_len, pack.sequence_length, pack.vision_tokens) != (
            first.und_len,
            first.sequence_length,
            first.vision_tokens,
        ):
            raise ValueError("joint request batch mixes pack layouts")
    mask = None
    if first.attention_mask is not None:
        mask = torch.cat([pack.attention_mask for pack in packs], dim=0)
    return EditPack(
        input_ids=torch.stack([pack.input_ids for pack in packs]),
        position_ids=torch.stack([pack.position_ids for pack in packs]),
        attention_mask=mask,
        text_indexes=first.text_indexes,
        und_len=first.und_len,
        sequence_length=first.sequence_length,
        vision_tokens=first.vision_tokens,
        real_text_length=first.real_text_length,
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
            Image.fromarray((frame.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8))
            for frame in images
        ]
        return {"payload": {"image": rendered}, "metadata": metadata}

    return post_process_func


logger = logging.getLogger(__name__)

__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "DEFAULT_GUIDANCE",
    "DEFAULT_STEPS",
    "EDIT_FLOW_SHIFT",
    "Cosmos3JointPipeline",
    "tokenize_prompt",
]

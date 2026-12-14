# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-graph replay of fixed-shape diffusion forwards.

A denoise loop calls the transformer once per step with the same tensor shapes;
only tensor contents change. Recording one step as a device graph and replaying
it for the following steps removes the per-kernel launch path, which pays when
a step is launch-bound (many small kernels per unit of device work) and its
shapes repeat across steps and requests. VAE encode/decode and the readout
transformer forward use the same mechanism outside the denoise loop.

Capture and replay are done by the platform's graphed-forward class
(``current_omni_platform.get_graphed_forward_cls()``: ``GraphedForward`` on
CUDA, ``XPUGraphedForward`` on XPU). It keys graphs by input shapes and
non-tensor values, keeps a small LRU, and falls back to eager on any capture
failure, agreed across the DiT ranks. This module decides whether a pipeline may
use one at all (:func:`build_denoise_graph_runner`) and lets state owned outside
the pipeline drop the graphs that froze it (:func:`invalidate_denoise_graphs`).

Safety contract for the step function: a replay re-runs the recorded kernels on
the captured buffers, so everything the step reads from outside its arguments
(module attributes, forward context) must keep the same storage while a graph is
resident, and must not change per step. The refusals below cover the
configurations that break the latter.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# A new shape (image size, prompt length) costs one capture; two resident
# graphs cover CFG-free and CFG requests without holding many graph pools.
DENOISE_GRAPH_MAX_ENTRIES = 2
FIXED_GRAPH_MAX_ENTRIES = 2

# Every live runner in this process, so state owned outside the pipeline (LoRA
# adapters) can drop the graphs that froze it.
_RUNNERS: weakref.WeakSet[GraphedForward] = weakref.WeakSet()


class _StepForward(nn.Module):
    """Adapts a step function to the keyword-only module forward the graph class wraps."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, **kwargs: Any) -> Any:
        return self._fn(**kwargs)


def invalidate_denoise_graphs(reason: str) -> None:
    """Drop every captured denoise graph in this process; later steps recapture.

    For state a graph froze that lives outside the step arguments and outside
    the pipeline, such as which LoRA adapter is active: its Python branches ran
    once at capture time, so a replay keeps the capture-time adapter.
    """
    for runner in list(_RUNNERS):
        if runner.num_graphs:
            logger.debug("%s: dropping %d captured denoise graph(s) (%s)", runner.name, runner.num_graphs, reason)
            runner.clear()


def release_denoise_graphs_after_denoise(od_config: Any, runner: GraphedForward | None) -> None:
    """Free ``runner``'s graph pools before decode if ``diffusion_graph_release_after_denoise`` is set.

    Resident graphs keep their memory pools through VAE decode, which can tip a
    request that fits eager into OOM. Dropping them returns that memory, and the
    next request recaptures.
    """
    if runner is None or not runner.num_graphs:
        return
    if not od_config.diffusion_graph_release_after_denoise:
        return
    logger.debug("%s: releasing %d captured denoise graph(s) before decode", runner.name, runner.num_graphs)
    runner.clear()
    current_omni_platform.empty_cache()


@contextmanager
def _cache_emptied_first() -> Iterator[None]:
    """Capture context with ``diffusion_graph_release_after_denoise``.

    The previous request's decode left its blocks cached in the default pool,
    which a new graph's private pool cannot reuse; returning them first keeps
    the recapture from stacking on top of them.
    """
    if not current_omni_platform.is_graph_capturing():
        current_omni_platform.empty_cache()
    yield


def _step_dependent_attention(od_config: Any) -> str | None:
    """Why attention would change from one denoise step to the next, if it would.

    Attention layers read the step index or timestep off the forward context, not
    off the step's arguments, so a replay would keep the capture step's choice.
    """
    kv_cache_dtype = od_config.diffusion_kv_cache_dtype
    if kv_cache_dtype not in (None, "auto", "float") and od_config.diffusion_kv_cache_skip_step_indices:
        return "diffusion_kv_cache_skip_steps makes KV quantization depend on the step index"
    # Checked even with an empty default: requests can bring their own ranges.
    if od_config.diffusion_attention_schedule is not None:
        return "diffusion_attention_schedule selects the attention profile by step index"
    attention_config = od_config.diffusion_attention_config
    if attention_config is not None:
        specs = [attention_config.default, *attention_config.per_role.values()]
        for spec in specs:
            skip_softmax = spec.skip_softmax if spec is not None else None
            if skip_softmax is not None and skip_softmax.disabled_until_timestep > 0:
                return "TRTLLM_ATTN skip_softmax.disabled_until_timestep makes attention depend on the timestep"
    return None


def _refusal(od_config: Any) -> str | None:
    # Lazy: the offloader package imports diffusion.data, which imports the LoRA
    # manager, which imports this module.
    from vllm_omni.diffusion.offloader.config import offload_enabled

    if od_config.enforce_eager:
        return "enforce_eager=True"
    kv_mode = DiffusionKVCacheMode(od_config.diffusion_kv_mode or DiffusionKVCacheMode.DENSE_LEGACY)
    if kv_mode is not DiffusionKVCacheMode.DENSE_LEGACY:
        # The attention layers take the paged KV adapter (block tables, slot
        # mapping) from the forward context, not from the step's arguments, so
        # a replay would keep reading the capture-time request's KV layout.
        return f"diffusion_kv_mode={kv_mode.value!r} reads per-request paged KV state outside the step arguments"
    if (step_dependent := _step_dependent_attention(od_config)) is not None:
        return step_dependent
    cache_backend = od_config.cache_backend or "none"
    if cache_backend != "none":
        return f"cache_backend={cache_backend!r} decides per step whether the transformer runs at all"
    if offload_enabled(od_config):
        # Every strategy (model-level, layerwise, distributed layerwise) and the
        # diffusion_offload_config API: hooks move or all-gather the weights.
        return "CPU offload moves the weights that a captured graph reads"
    parallel_config = od_config.parallel_config
    if parallel_config.pipeline_parallel_size > 1:
        return "pipeline parallelism hands intermediate tensors between stages"
    if parallel_config.data_parallel_size > 1:
        # Replicas serve different requests, so one can capture a new shape while
        # another replays; the world-group capture agreement would then pair with
        # another replica's next collective and hang.
        return "data parallel replicas capture independently, so the capture agreement across ranks would deadlock"
    return None


def _capture_agreement_group() -> torch.distributed.ProcessGroup | None:
    """The DiT ranks' group, so a capture failure on one rank turns graphs off on all."""
    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    try:
        world = get_world_group()
    except AssertionError:
        return None
    return world.device_group if world.world_size > 1 else None


def _multi_rank_refusal(group: torch.distributed.ProcessGroup | None) -> str | None:
    # torch 2.14.0+xpu / oneCCL 2022.1.2: an XPU graph never frees the buffers of
    # the collectives it recorded, so every recapture leaks activation-sized memory
    # until the device runs out (a TP4 + EP DiT on B70 dies within a few requests).
    # Lift this refusal once the leak is fixed upstream.
    if group is not None and current_omni_platform.device_type == "xpu":
        return "XPU graphs leak the buffers of every captured collective, so a multi-rank DiT runs out of memory"
    return None


def _build_graph_runner(
    od_config: Any,
    fn: Callable[..., Any],
    name: str,
    *,
    refusal: str | None = None,
    release: bool = False,
    capture_agreement: bool = True,
    max_entries: int = DENOISE_GRAPH_MAX_ENTRIES,
) -> GraphedForward | None:
    """Build a graph runner, optionally joining the cross-rank capture agreement.

    ``fn`` takes keyword-only tensors/containers/primitives and returns a tensor
    or a container of tensors. The caller uses the runner with the same kwargs;
    each call returns fresh output tensors.
    """
    from vllm_omni.diffusion.distributed.utils import get_local_device

    requested = bool(od_config.diffusion_use_graph)
    # Stated either way: a silent None is indistinguishable from "engaged and did not pay".
    logger.info("%s: diffusion_use_graph=%s", name, requested)
    if not requested:
        return None
    refusal = refusal or _refusal(od_config)
    group = _capture_agreement_group()
    refusal = refusal or _multi_rank_refusal(group)
    if refusal is not None:
        logger.warning("%s: diffusion_use_graph ignored because %s", name, refusal)
        return None
    device = get_local_device()
    graph_cls = current_omni_platform.get_graphed_forward_cls()
    runner = graph_cls(
        _StepForward(fn),
        device=device,
        max_entries=max_entries,
        warmup_iters=1,
        group=group if capture_agreement else None,
        name=name,
        capture_context=_cache_emptied_first if release else None,
    )
    if not runner.enabled:
        logger.warning(
            "%s: diffusion_use_graph ignored because %s cannot capture device graphs on %s",
            name,
            graph_cls.__name__,
            device,
        )
        return None
    _RUNNERS.add(runner)
    return runner


def build_denoise_graph_runner(
    od_config: Any,
    fn: Callable[..., Any],
    name: str,
    *,
    refusal: str | None = None,
) -> GraphedForward | None:
    """Return a graphed denoise-step runner when the profile opts in.

    ``fn`` takes keyword arguments only (tensors, dicts/lists/tuples of them,
    and primitives) and returns a tensor or a container of tensors. ``refusal``
    lets the pipeline add its own reason to stay eager. The runner is called as
    ``runner(**kwargs)`` and returns fresh tensors on every call.
    """
    return _build_graph_runner(
        od_config,
        fn,
        name,
        refusal=refusal,
        release=bool(od_config.diffusion_graph_release_after_denoise),
    )


def build_fixed_graph_runner(
    od_config: Any,
    fn: Callable[..., Any],
    name: str,
    *,
    capture_agreement: bool = True,
) -> GraphedForward | None:
    """Return a replayed runner for a fixed-shape forward outside the denoise loop.

    VAE encode/decode and the readout transformer pass use this helper. They
    are captured only when ``diffusion_use_graph`` is enabled and the platform
    supports graph replay; a failed capture falls back to eager execution.
    Fixed forwards that run on every CFG rank keep the capture agreement, so a
    failed capture disables the runner on all ranks. The readout runs only on
    rank 0 and passes ``capture_agreement=False``; it captures rank-locally.
    Fixed graphs are disabled when ``diffusion_graph_release_after_denoise`` is
    set, so that option keeps its eager decode-memory contract.
    """
    if bool(od_config.diffusion_graph_release_after_denoise):
        logger.info("%s: fixed graph disabled by diffusion_graph_release_after_denoise", name)
        return None
    return _build_graph_runner(
        od_config,
        fn,
        name,
        capture_agreement=capture_agreement,
        max_entries=FIXED_GRAPH_MAX_ENTRIES,
    )


def _pipeline_has_graph_runner(pipeline: Any) -> bool:
    """Whether the pipeline declares a graph runner, denoise or fixed-shape.

    Denoise pipelines assign ``_denoise_graph_runner``. Pipelines with fixed-shape
    graphs assign a runner under a name ending in ``_graph`` or ``_graph_runner``
    (``None`` when the builder refused, which the builder already reports); either
    declaration means ``diffusion_use_graph`` was consumed.
    """
    if hasattr(pipeline, "_denoise_graph_runner"):
        return True
    return any(name.endswith(("_graph", "_graph_runner")) for name in vars(pipeline))


def warn_if_denoise_graph_unsupported(od_config: Any, pipeline: Any) -> None:
    """Say so when ``diffusion_use_graph`` is set on a pipeline that never builds a runner.

    Pipelines opt in by assigning a graph runner attribute: ``_denoise_graph_runner``
    (``None`` when refused, which :func:`build_denoise_graph_runner` already reports),
    or a fixed-shape runner such as ``_detector_graph``. Anything else would ignore
    the flag silently.
    """
    if od_config.diffusion_use_graph and not _pipeline_has_graph_runner(pipeline):
        logger.warning(
            "diffusion_use_graph=True is ignored: %s does not support denoise graphs; running eager.",
            type(pipeline).__name__,
        )

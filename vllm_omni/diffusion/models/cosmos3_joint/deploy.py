# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deploy topology for the joint Cosmos3 serving model.

The generic ``cosmos3_omni_deploy`` overlay declares a video output and the
``Cosmos3OmniDiffusersPipeline`` arch, so an image-editing request against it is
rejected as unsupported image generation. This topology declares the joint arch
and an image output, which lets ``--deploy-config`` express the joint profiles
(CFG parallelism, request batching) instead of passing ``--stage-overrides``.

    vllm serve <export> --omni \\
      --deploy-config scripts/evaluation/config/cosmos3_joint_deploy_1gpu.yaml
"""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

COSMOS3_JOINT_DEPLOY_PIPELINE = PipelineConfig(
    model_type="cosmos3_joint_deploy",
    model_arch="Cosmos3JointPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="image",
            model_arch="Cosmos3JointPipeline",
        ),
    ),
)

__all__ = ["COSMOS3_JOINT_DEPLOY_PIPELINE"]

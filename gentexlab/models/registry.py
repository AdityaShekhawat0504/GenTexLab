from __future__ import annotations

from gentexlab.experiments.schema import ModelConfig
from gentexlab.models.base import TextureGenerator
from gentexlab.models.diffusers_pipeline import DiffusersTextureGenerator
from gentexlab.models.procedural import ProceduralTextureGenerator


def create_generator(model_config: ModelConfig) -> TextureGenerator:
    name = model_config.name.lower()

    if name in {"procedural-baseline", "procedural", "lightweight-diffusion"}:
        return ProceduralTextureGenerator(model_name=model_config.name, model_id=model_config.model_id)

    if name in {"stable-diffusion", "sdxl", "sdxl-turbo"}:
        return DiffusersTextureGenerator(
            model_name=model_config.name,
            model_id=model_config.model_id,
            guidance_scale=model_config.guidance_scale,
            num_inference_steps=model_config.num_inference_steps,
            precision=model_config.precision,
            device=model_config.device,
            disable_safety_checker=model_config.disable_safety_checker,
        )

    if model_config.provider == "diffusers":
        return DiffusersTextureGenerator(
            model_name=model_config.name,
            model_id=model_config.model_id,
            guidance_scale=model_config.guidance_scale,
            num_inference_steps=model_config.num_inference_steps,
            precision=model_config.precision,
            device=model_config.device,
            disable_safety_checker=model_config.disable_safety_checker,
        )

    raise ValueError(f"Unsupported model configuration: {model_config.name}")

from __future__ import annotations

from typing import Any

from gentexlab.image_utils import ImageData
from gentexlab.models.base import GenerationOutput, TextureGenerator


DEFAULT_MODEL_IDS = {
    "stable-diffusion": "runwayml/stable-diffusion-v1-5",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
}


class DiffusersTextureGenerator(TextureGenerator):
    _pipeline_cache: dict[str, Any] = {}

    def __init__(
        self,
        model_name: str,
        model_id: str | None = None,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 30,
        precision: str = "float16",
        device: str = "auto",
        disable_safety_checker: bool = True,
    ) -> None:
        super().__init__(model_name=model_name, model_id=model_id or DEFAULT_MODEL_IDS.get(model_name, model_name))
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps
        self.precision = precision
        self.device = device
        self.disable_safety_checker = disable_safety_checker

    def generate(
        self,
        prompt: str,
        category: str,
        width: int,
        height: int,
        seed: int,
        negative_prompt: str = "",
        **kwargs: Any,
    ) -> GenerationOutput:
        pipeline, torch = self._load_pipeline()
        generator_device = pipeline.device.type if hasattr(pipeline, "device") else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        result = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.num_inference_steps,
            generator=generator,
        )
        pil_image = result.images[0].convert("RGB")
        image = self._pil_to_image_data(pil_image)
        metadata = {
            "backend": "diffusers",
            "resolved_model_id": self.model_id,
            "device": str(getattr(pipeline, "device", "unknown")),
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "disable_safety_checker": self.disable_safety_checker,
        }
        return GenerationOutput(image=image, metadata=metadata)

    def _load_pipeline(self) -> tuple[Any, Any]:
        if self.model_id in self._pipeline_cache:
            cached = self._pipeline_cache[self.model_id]
            return cached["pipeline"], cached["torch"]

        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError(
                "Diffusers backend is unavailable. Install torch and diffusers to use "
                f"model '{self.model_name}'."
            ) from exc

        if self.device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                resolved_device = "mps"
            else:
                resolved_device = "cpu"
        else:
            resolved_device = self.device

        # Float16 is not a reliable default on CPU or Apple MPS for this pipeline.
        if resolved_device in {"cpu", "mps"} and self.precision == "float16":
            dtype = torch.float32
        else:
            dtype = getattr(torch, self.precision, torch.float16)

        pipeline = AutoPipelineForText2Image.from_pretrained(self.model_id, torch_dtype=dtype)
        if self.disable_safety_checker and hasattr(pipeline, "safety_checker"):
            pipeline.safety_checker = None
            if hasattr(pipeline, "requires_safety_checker"):
                pipeline.requires_safety_checker = False
        pipeline = pipeline.to(resolved_device)
        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing()

        self._pipeline_cache[self.model_id] = {"pipeline": pipeline, "torch": torch}
        return pipeline, torch

    @staticmethod
    def _pil_to_image_data(pil_image: Any) -> ImageData:
        width, height = pil_image.size
        flat_pixels = list(pil_image.getdata())
        rows = [flat_pixels[index : index + width] for index in range(0, len(flat_pixels), width)]
        return ImageData(width=width, height=height, pixels=rows)

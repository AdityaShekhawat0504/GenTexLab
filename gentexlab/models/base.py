from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gentexlab.image_utils import ImageData


@dataclass(slots=True)
class GenerationOutput:
    image: ImageData
    metadata: dict[str, Any] = field(default_factory=dict)


class TextureGenerator:
    def __init__(self, model_name: str, model_id: str | None = None) -> None:
        self.model_name = model_name
        self.model_id = model_id or model_name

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
        raise NotImplementedError


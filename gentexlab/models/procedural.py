from __future__ import annotations

import hashlib
import math
from typing import Any

from gentexlab.image_utils import ImageData, blend_color
from gentexlab.models.base import GenerationOutput, TextureGenerator


PALETTES = {
    "wood": ((74, 45, 28), (189, 140, 83), (227, 194, 143)),
    "metal": ((66, 72, 78), (142, 150, 157), (215, 221, 227)),
    "fabric": ((53, 67, 91), (153, 105, 79), (214, 198, 177)),
    "stone": ((76, 76, 81), (145, 139, 128), (214, 208, 197)),
    "plastic": ((45, 85, 121), (126, 177, 188), (227, 235, 239)),
    "generic": ((52, 62, 66), (136, 156, 158), (228, 232, 229)),
}


class ProceduralTextureGenerator(TextureGenerator):
    """Deterministic, seamless procedural baseline used for pipeline validation."""

    def __init__(self, model_name: str = "procedural-baseline", model_id: str | None = None) -> None:
        super().__init__(model_name=model_name, model_id=model_id or "procedural/internal-v1")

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
        category = category or "generic"
        lowered = prompt.lower()
        if category == "generic":
            for known in PALETTES:
                if known in lowered:
                    category = known
                    break

        digest = hashlib.sha256(f"{prompt}|{seed}|{negative_prompt}".encode("utf-8")).digest()
        phases = [value / 255.0 * 2.0 * math.pi for value in digest[:8]]
        weights = [0.55 + (value / 255.0) * 0.9 for value in digest[8:16]]
        palette = PALETTES.get(category, PALETTES["generic"])

        pixels: list[list[tuple[int, int, int]]] = []
        for y in range(height):
            row: list[tuple[int, int, int]] = []
            v = 2.0 * math.pi * y / max(1, height)
            for x in range(width):
                u = 2.0 * math.pi * x / max(1, width)
                texture_value = self._pattern_value(category, u, v, phases, weights)
                accent_value = self._accent_value(category, u, v, phases, weights)
                base_color = blend_color(palette[0], palette[1], texture_value)
                highlight_color = blend_color(base_color, palette[2], 0.28 + 0.42 * accent_value)
                row.append(highlight_color)
            pixels.append(row)

        image = ImageData(width=width, height=height, pixels=pixels)
        metadata = {
            "backend": "procedural",
            "negative_prompt_used": bool(negative_prompt),
            "category": category,
        }
        return GenerationOutput(image=image, metadata=metadata)

    def _pattern_value(
        self,
        category: str,
        u: float,
        v: float,
        phases: list[float],
        weights: list[float],
    ) -> float:
        noise = (
            math.sin(weights[0] * u + phases[0]) * math.cos(weights[1] * v + phases[1])
            + 0.5 * math.sin(weights[2] * (u + v) + phases[2])
            + 0.35 * math.cos(weights[3] * (u - v) + phases[3])
        )
        noise = 0.5 + 0.5 * math.tanh(noise)

        if category == "wood":
            rings = 0.5 + 0.5 * math.sin(5.0 * math.sin(u) + 11.0 * math.cos(v) + phases[4])
            grain = 0.5 + 0.5 * math.sin(18.0 * u + 2.0 * noise + phases[5])
            return max(0.0, min(1.0, 0.68 * rings + 0.32 * grain))
        if category == "metal":
            brushed = 0.5 + 0.5 * math.sin(26.0 * u + 1.3 * math.sin(4.0 * v + phases[4]))
            pitting = 0.5 + 0.5 * math.sin(8.0 * (u + v) + phases[5]) * noise
            return max(0.0, min(1.0, 0.74 * brushed + 0.26 * pitting))
        if category == "fabric":
            warp = abs(math.sin(15.0 * u + phases[4]))
            weft = abs(math.sin(15.0 * v + phases[5]))
            weave = 0.5 * warp + 0.5 * weft
            return max(0.0, min(1.0, 0.25 + 0.75 * weave * (0.75 + 0.25 * noise)))
        if category == "stone":
            speckle = (
                0.45 * math.sin(9.0 * u + phases[4])
                + 0.35 * math.cos(11.0 * v + phases[5])
                + 0.20 * math.sin(7.0 * (u + v) + phases[6])
            )
            speckle = 0.5 + 0.5 * speckle
            return max(0.0, min(1.0, 0.55 * noise + 0.45 * speckle))
        if category == "plastic":
            sheen = 0.5 + 0.5 * math.cos(3.0 * u + 2.0 * v + phases[4])
            micro = 0.5 + 0.5 * math.sin(12.0 * (u - v) + phases[5])
            return max(0.0, min(1.0, 0.82 * sheen + 0.18 * micro))
        return max(0.0, min(1.0, noise))

    def _accent_value(
        self,
        category: str,
        u: float,
        v: float,
        phases: list[float],
        weights: list[float],
    ) -> float:
        accent = (
            0.5
            + 0.25 * math.sin(weights[4] * u + phases[6])
            + 0.25 * math.cos(weights[5] * v + phases[7])
        )
        if category == "metal":
            accent = 0.6 + 0.4 * accent
        elif category == "stone":
            accent = 0.35 + 0.65 * accent
        return max(0.0, min(1.0, accent))


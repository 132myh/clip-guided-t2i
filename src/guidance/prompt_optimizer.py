"""Style-aware prompt enhancement, ensembling, negative prompting, and diff tools."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


class PromptOptimizer:
    """Pure-Python prompt engineering utilities for CLIP and Latent Diffusion."""

    DEFAULT_NEGATIVE_PROMPT = (
        "blurry, distorted, deformed, low quality, artifacts, oversaturated, "
        "watermark, text overlay, ugly, out of frame, noise"
    )

    STYLE_MODIFIERS: Dict[str, str] = {
        "balanced": "richly detailed, balanced composition, crisp focus, harmonious lighting",
        "photorealistic": (
            "photorealistic, 85mm lens, natural global illumination, sharp texture, "
            "high dynamic range, documentary photography"
        ),
        "artistic": (
            "expressive fine art illustration, masterful brushwork, rich color harmony, "
            "museum quality, textured canvas"
        ),
        "cinematic": (
            "cinematic framing, volumetric lighting, dramatic atmosphere, ultra-detailed, "
            "color graded film still"
        ),
        "minimal": "clean composition, crisp detail, clear subject",
    }

    @classmethod
    def enhance_prompt(cls, prompt: str, style: str = "balanced") -> str:
        """Expand a concise user prompt with structured quality and lighting descriptors."""
        clean = prompt.strip().rstrip(".")
        if not clean:
            return clean
        modifier = cls.STYLE_MODIFIERS.get(style, cls.STYLE_MODIFIERS["balanced"])
        return f"{clean}, {modifier}"

    @classmethod
    def build_prompt_ensemble(
        cls, prompt: str, style: str = "balanced"
    ) -> Tuple[List[str], List[float]]:
        """Construct weighted prompt variants for CLIP text embedding ensembling."""
        clean = prompt.strip().rstrip(".")
        if not clean:
            raise ValueError("Prompt must be non-empty")

        modifier = cls.STYLE_MODIFIERS.get(style, cls.STYLE_MODIFIERS["balanced"])
        variants = [
            clean,
            f"{clean}, {modifier}",
            f"a high resolution, finely composed visual depiction of {clean}",
            f"{clean}, coherent structure and vivid aesthetic clarity",
        ]
        weights = [0.50, 0.25, 0.15, 0.10]
        return variants, weights

    @staticmethod
    def compare_prompt_diff(prompt_a: str, prompt_b: str) -> str:
        """Summarize added and removed tokens between two prompt revisions."""
        tokens_a = [t.lower() for t in re.findall(r"[A-Za-z0-9'-]+", prompt_a)]
        tokens_b = [t.lower() for t in re.findall(r"[A-Za-z0-9'-]+", prompt_b)]
        set_a, set_b = set(tokens_a), set(tokens_b)

        added = [t for t in dict.fromkeys(tokens_b) if t not in set_a]
        removed = [t for t in dict.fromkeys(tokens_a) if t not in set_b]

        parts: List[str] = []
        if added:
            parts.append(f"+Added ({len(added)}): {', '.join(added[:16])}")
        if removed:
            parts.append(f"-Removed ({len(removed)}): {', '.join(removed[:16])}")
        if not parts:
            return "No lexical differences (identical prompt)."
        return " | ".join(parts)

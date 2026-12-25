"""Next-generation fast baseline: SDXL-Turbo (Adversarial Diffusion Distillation)."""

from __future__ import annotations

from typing import Optional

import torch

from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


class SDXLTurboGenerator:
    """Fast 1–4 step SDXL-Turbo generator via HuggingFace Diffusers.

    SDXL-Turbo is distilled with Adversarial Diffusion Distillation (ADD) and
    requires ``guidance_scale=0.0`` (Classifier-Free Guidance disabled).
    """

    def __init__(
        self,
        model_id: str = "stabilityai/sdxl-turbo",
        device: Optional[str] = None,
    ) -> None:
        from diffusers import AutoPipelineForText2Image

        self.device = device or get_device()
        self.loaded_repo = model_id
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        load_kwargs = {"torch_dtype": dtype}
        if self.device.startswith("cuda"):
            load_kwargs["variant"] = "fp16"

        try:
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **load_kwargs)
        except Exception:
            # Fallback when fp16 variant files are unavailable or loading on CPU
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)

        self.pipe = self.pipe.to(self.device)
        if hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        if hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()
        self.pipe.set_progress_bar_config(disable=True)

    def generate(
        self,
        prompt: str,
        size: int = 512,
        steps: int = 4,
        cfg_scale: float = 0.0,
        prompt_strategy: str = "raw",
        style: str = "balanced",
        seed: int = 42,
    ) -> GenerationResult:
        """Generate an image in 1–4 steps with SDXL-Turbo."""
        seed_everything(seed)

        effective_prompt = prompt
        if prompt_strategy in ("enhanced", "enhanced_negative"):
            effective_prompt = PromptOptimizer.enhance_prompt(prompt, style=style)

        with VRAMTracker(self.device) as tracker:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            out = self.pipe(
                prompt=effective_prompt,
                height=size,
                width=size,
                num_inference_steps=max(1, int(steps)),
                guidance_scale=float(cfg_scale),
                generator=gen,
            )
            image = out.images[0]

        return GenerationResult(
            image=image,
            model_name="SDXL-Turbo (ADD)",
            prompt=prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=[],
            metadata={
                "repo": self.loaded_repo,
                "effective_prompt": effective_prompt,
                "prompt_strategy": prompt_strategy,
                "cfg_scale": float(cfg_scale),
                "steps": max(1, int(steps)),
                "size": size,
                "seed": seed,
            },
        )

    def unload(self) -> None:
        """Release SDXL-Turbo pipeline weights from GPU memory."""
        del self.pipe
        flush_gpu()

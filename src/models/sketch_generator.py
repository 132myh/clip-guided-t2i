"""Bonus Module II: Multimodal Text + Sketch-to-Image via ControlNet-Scribble."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult, load_pretrained_with_fallback
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


def preprocess_sketch(sketch_img: Any, size: int = 512) -> Any:
    """Convert a user drawing (white-on-black or black-on-white) to ControlNet scribble RGB."""
    from PIL import Image, ImageOps

    gray = sketch_img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)

    # ControlNet-Scribble expects white strokes on a black background
    if arr.mean() > 127.0:
        gray = ImageOps.invert(gray)
        arr = np.asarray(gray, dtype=np.float32)

    # Normalize crisp strokes
    binary = ((arr > 32.0).astype(np.uint8)) * 255
    return Image.fromarray(binary, mode="L").convert("RGB")


class SketchToImageGenerator:
    """Generates images conditioned jointly on natural language text and a hand-drawn sketch."""

    def __init__(
        self,
        controlnet_id: str = "lllyasviel/sd-controlnet-scribble",
        sd_primary: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        sd_fallback: str = "sd-legacy/stable-diffusion-v1-5",
        device: Optional[str] = None,
    ) -> None:
        from diffusers import (
            ControlNetModel,
            DDIMScheduler,
            StableDiffusionControlNetPipeline,
        )

        self.device = device or get_device()
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
        self.pipe, self.loaded_repo = load_pretrained_with_fallback(
            lambda rid: StableDiffusionControlNetPipeline.from_pretrained(
                rid,
                controlnet=self.controlnet,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ),
            sd_primary,
            sd_fallback,
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        if hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        elif hasattr(getattr(self.pipe, "unet", None), "set_attention_slice"):
            self.pipe.unet.set_attention_slice("auto")
        if hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()
        elif hasattr(getattr(self.pipe, "vae", None), "enable_slicing"):
            self.pipe.vae.enable_slicing()
        self.pipe.set_progress_bar_config(disable=True)

    def generate(
        self,
        prompt: str,
        sketch_image: Any,
        size: int = 512,
        steps: int = 30,
        cfg_scale: float = 7.5,
        control_scale: float = 0.9,
        enhance_prompt: bool = True,
        seed: int = 42,
    ) -> GenerationResult:
        """Synthesize an image guided by both text prompt and scribble contour."""
        seed_everything(seed)
        scribble = preprocess_sketch(sketch_image, size=size)
        effective_prompt = PromptOptimizer.enhance_prompt(prompt) if enhance_prompt else prompt
        negative_prompt = PromptOptimizer.DEFAULT_NEGATIVE_PROMPT

        with VRAMTracker(self.device) as tracker:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            out = self.pipe(
                prompt=effective_prompt,
                negative_prompt=negative_prompt,
                image=scribble,
                height=size,
                width=size,
                num_inference_steps=steps,
                guidance_scale=cfg_scale,
                controlnet_conditioning_scale=control_scale,
                generator=gen,
            )

        return GenerationResult(
            image=out.images[0],
            model_name="ControlNet-Scribble (Text + Sketch)",
            prompt=prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=[],
            metadata={
                "sd_repo": self.loaded_repo,
                "control_scale": control_scale,
                "cfg_scale": cfg_scale,
                "steps": steps,
                "size": size,
                "effective_prompt": effective_prompt,
                "preprocessed_sketch": scribble,
                "seed": seed,
            },
        )

    def unload(self) -> None:
        """Release ControlNet and SD pipeline from GPU memory."""
        del self.pipe
        del self.controlnet
        flush_gpu()

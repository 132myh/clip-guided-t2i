"""Model C: Latent Diffusion (Stable Diffusion v1.5) + Prompt Optimization & CLIP Reranking."""

from __future__ import annotations

from typing import Any, Optional

import torch

from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult, load_pretrained_with_fallback
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


class LatentDiffusionGenerator:
    """Stable Diffusion v1.5 with DDIM, structured prompt strategies, and CLIP Best-of-N reranking."""

    def __init__(
        self,
        sd_primary: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        sd_fallback: str = "sd-legacy/stable-diffusion-v1-5",
        device: Optional[str] = None,
    ) -> None:
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.device = device or get_device()
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.pipe, self.loaded_repo = load_pretrained_with_fallback(
            lambda rid: StableDiffusionPipeline.from_pretrained(
                rid,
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

        self._rerank_clip: Any = None
        self._rerank_preprocess: Any = None
        self._rerank_tokenizer: Any = None

    def _ensure_reranker(self) -> None:
        if self._rerank_clip is not None:
            return
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai", device=self.device
        )
        model.eval()
        self._rerank_clip = model
        self._rerank_preprocess = preprocess
        self._rerank_tokenizer = open_clip.get_tokenizer("ViT-B-32")

    @torch.no_grad()
    def _score_candidate(self, image: Any, prompt: str) -> float:
        import torch.nn.functional as F

        self._ensure_reranker()
        img_t = self._rerank_preprocess(image).unsqueeze(0).to(self.device)
        txt_t = self._rerank_tokenizer([prompt]).to(self.device)
        img_e = F.normalize(self._rerank_clip.encode_image(img_t).float(), dim=-1)
        txt_e = F.normalize(self._rerank_clip.encode_text(txt_t).float(), dim=-1)
        return float((img_e * txt_e).sum(dim=-1).item())

    def generate(
        self,
        prompt: str,
        size: int = 512,
        steps: int = 30,
        cfg_scale: float = 7.5,
        prompt_strategy: str = "enhanced_negative",
        style: str = "balanced",
        custom_negative_prompt: Optional[str] = None,
        rerank_n: int = 1,
        seed: int = 42,
    ) -> GenerationResult:
        """Generate image(s) using CFG and optional prompt optimization + CLIP reranking."""
        seed_everything(seed)

        effective_prompt = prompt
        if prompt_strategy in ("enhanced", "enhanced_negative"):
            effective_prompt = PromptOptimizer.enhance_prompt(prompt, style=style)

        negative_prompt = None
        if prompt_strategy in ("negative", "enhanced_negative"):
            negative_prompt = custom_negative_prompt or PromptOptimizer.DEFAULT_NEGATIVE_PROMPT

        candidates = []
        with VRAMTracker(self.device) as tracker:
            for k in range(max(1, rerank_n)):
                gen = torch.Generator(device=self.device).manual_seed(seed + k)
                out = self.pipe(
                    prompt=effective_prompt,
                    negative_prompt=negative_prompt,
                    height=size,
                    width=size,
                    num_inference_steps=steps,
                    guidance_scale=cfg_scale,
                    generator=gen,
                )
                candidates.append(out.images[0])

            if len(candidates) == 1:
                best_img = candidates[0]
                rerank_scores = []
            else:
                rerank_scores = [self._score_candidate(im, prompt) for im in candidates]
                best_idx = max(range(len(candidates)), key=lambda i: rerank_scores[i])
                best_img = candidates[best_idx]

        return GenerationResult(
            image=best_img,
            model_name="Latent Diffusion (SD v1.5)",
            prompt=prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=[],
            metadata={
                "sd_repo": self.loaded_repo,
                "effective_prompt": effective_prompt,
                "negative_prompt": negative_prompt,
                "prompt_strategy": prompt_strategy,
                "cfg_scale": cfg_scale,
                "steps": steps,
                "size": size,
                "rerank_n": rerank_n,
                "rerank_scores": rerank_scores,
                "seed": seed,
            },
        )

    def unload(self) -> None:
        """Release pipeline and optional CLIP reranker from GPU memory."""
        del self.pipe
        if self._rerank_clip is not None:
            del self._rerank_clip
            self._rerank_clip = None
        flush_gpu()

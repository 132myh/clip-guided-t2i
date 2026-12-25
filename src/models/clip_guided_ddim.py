"""Model B: CLIP-Guided DDIM Diffusion with explicit reverse-step gradient injection."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from src.guidance.clip_losses import CLIPGuidanceEngine
from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult, load_pretrained_with_fallback
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


def _decode_pil(tensor_neg1_pos1: torch.Tensor) -> Any:
    from PIL import Image

    arr = (
        ((tensor_neg1_pos1.detach() + 1.0) / 2.0)
        .clamp(0.0, 1.0)[0]
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return Image.fromarray(arr)


class CLIPGuidedDDIMGenerator:
    """Explicit CLIP gradient guidance injected during reverse DDIM denoising.

    At every step t, predicts noise eps_theta, estimates Tweedie clean latent z0_hat,
    decodes through the VAE, computes CLIP alignment loss, and modifies eps_theta
    using Dhariwal & Nichol's guided score rule:
        eps_tilde = eps_theta + gamma * sqrt(1 - alpha_bar_t) * grad_{z_t}(L_CLIP).
    """

    def __init__(
        self,
        sd_primary: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        sd_fallback: str = "sd-legacy/stable-diffusion-v1-5",
        clip_backbones: Sequence[Tuple[str, str]] = (("ViT-B-32", "openai"),),
        device: Optional[str] = None,
    ) -> None:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = device or get_device()
        half_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.clip_engine = CLIPGuidanceEngine(backbones=clip_backbones, device=self.device)

        self.unet, self.loaded_repo = load_pretrained_with_fallback(
            lambda rid: UNet2DConditionModel.from_pretrained(rid, subfolder="unet", torch_dtype=half_dtype),
            sd_primary,
            sd_fallback,
        )
        self.unet = self.unet.to(self.device).eval()
        if hasattr(self.unet, "set_attention_slice"):
            self.unet.set_attention_slice("auto")

        # Keep VAE in float32 with slicing so Tweedie backprop never overflows fp16
        self.vae = AutoencoderKL.from_pretrained(
            self.loaded_repo, subfolder="vae", torch_dtype=torch.float32
        ).to(self.device).eval()
        if hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()

        self.tokenizer = CLIPTokenizer.from_pretrained(self.loaded_repo, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.loaded_repo, subfolder="text_encoder", torch_dtype=half_dtype
        ).to(self.device).eval()

        self.scheduler = DDIMScheduler.from_pretrained(self.loaded_repo, subfolder="scheduler")

        for mod in (self.unet, self.vae, self.text_encoder):
            for p in mod.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def _encode_sd_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(
            [text],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        return self.text_encoder(tokens)[0]

    def generate(
        self,
        prompt: str,
        size: int = 384,
        steps: int = 40,
        mode: str = "hybrid",
        clip_guidance_scale: float = 12.0,
        cfg_scale: Optional[float] = None,
        loss_type: str = "spherical_cutouts_tv",
        num_cutouts: int = 8,
        tv_weight: float = 0.002,
        range_weight: float = 0.05,
        neg_weight: float = 0.3,
        use_negative_prompt: bool = True,
        use_prompt_ensemble: bool = False,
        seed: int = 42,
    ) -> GenerationResult:
        """Generate an image via DDIM with explicit CLIP gradient guidance."""
        seed_everything(seed)
        if cfg_scale is None:
            cfg_scale = 0.0 if mode == "pure_clip" else 5.0

        if use_prompt_ensemble:
            pos_prompts, weights = PromptOptimizer.build_prompt_ensemble(prompt)
        else:
            pos_prompts, weights = [prompt], [1.0]
        neg_prompts = [PromptOptimizer.DEFAULT_NEGATIVE_PROMPT] if use_negative_prompt else None

        text_bundle = self.clip_engine.encode_prompts(
            pos_prompts, weights=weights, negative_prompts=neg_prompts
        )

        uncond_emb = self._encode_sd_text("")
        cond_emb = self._encode_sd_text(prompt) if cfg_scale > 0 else uncond_emb
        unet_dtype = self.unet.dtype

        self.scheduler.set_timesteps(steps, device=self.device)
        lat_h, lat_w = size // 8, size // 8
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn(
            (1, self.unet.config.in_channels, lat_h, lat_w),
            generator=generator,
            device=self.device,
            dtype=unet_dtype,
        )
        latents = latents * self.scheduler.init_noise_sigma

        scaling_factor = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device, dtype=torch.float32)

        history: List[Dict[str, Any]] = []

        with VRAMTracker(self.device) as tracker:
            for idx, t in enumerate(self.scheduler.timesteps):
                # 1. Predict noise with optional CFG
                with torch.no_grad():
                    latent_in = self.scheduler.scale_model_input(latents, t)
                    if cfg_scale > 0:
                        batch_in = torch.cat([latent_in, latent_in], dim=0)
                        emb_in = torch.cat([uncond_emb, cond_emb], dim=0)
                        noise_pred = self.unet(batch_in, t, encoder_hidden_states=emb_in).sample
                        eps_uncond, eps_cond = noise_pred.chunk(2)
                        eps_theta = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
                    else:
                        eps_theta = self.unet(latent_in, t, encoder_hidden_states=uncond_emb).sample

                # 2. Explicit CLIP gradient via Tweedie clean-latent estimate
                step_metrics: Dict[str, float] = {"total_loss": 0.0, "align_loss": 0.0}
                frac = idx / max(1, len(self.scheduler.timesteps) - 1)
                # Active during semantic formation (0..0.85), cosine-decayed to 0 for final texture refinement
                if frac <= 0.85:
                    decay_weight = 0.5 * (1.0 + math.cos(math.pi * (frac / 0.85)))
                else:
                    decay_weight = 0.0

                if clip_guidance_scale > 0 and decay_weight > 0.0:
                    t_int = int(t.item()) if hasattr(t, "item") else int(t)
                    alpha_bar = alphas_cumprod[t_int].clamp(min=1e-5)
                    sqrt_alpha_bar = alpha_bar.sqrt()
                    sqrt_one_minus = (1.0 - alpha_bar).sqrt()

                    z_in = latents.detach().float().requires_grad_(True)
                    z0_hat = (z_in - sqrt_one_minus * eps_theta.detach().float()) / sqrt_alpha_bar
                    x0_decoded = self.vae.decode(z0_hat / scaling_factor).sample
                    x0_01 = (x0_decoded + 1.0) / 2.0

                    loss, step_metrics = self.clip_engine.compute_loss(
                        x0_01,
                        text_bundle=text_bundle,
                        loss_type=loss_type,
                        use_cutouts=(num_cutouts > 1),
                        num_cutouts=num_cutouts,
                        tv_weight=tv_weight,
                        range_weight=range_weight,
                        neg_weight=neg_weight,
                    )
                    grad = torch.autograd.grad(loss, z_in)[0]
                    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                    grad_dir = grad / grad.norm().clamp(min=1e-8)

                    eps_float = eps_theta.float()
                    delta = clip_guidance_scale * decay_weight * sqrt_one_minus * grad_dir
                    max_delta_norm = 0.45 * eps_float.norm().clamp(min=1e-6)
                    delta_norm = delta.norm()
                    if delta_norm > max_delta_norm:
                        delta = delta * (max_delta_norm / delta_norm)

                    eps_theta = (eps_float + delta).to(unet_dtype)

                with torch.no_grad():
                    latents = self.scheduler.step(eps_theta, t, latents).prev_sample

                step_metrics["step"] = idx + 1
                step_metrics["timestep"] = int(t.item()) if hasattr(t, "item") else int(t)
                history.append(step_metrics)

            with torch.no_grad():
                decoded = self.vae.decode(latents.float() / scaling_factor).sample
                final_image = _decode_pil(decoded)

        return GenerationResult(
            image=final_image,
            model_name=f"CLIP-Guided DDIM ({mode})",
            prompt=prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=history,
            metadata={
                "sd_repo": self.loaded_repo,
                "mode": mode,
                "clip_guidance_scale": clip_guidance_scale,
                "cfg_scale": cfg_scale,
                "loss_type": loss_type,
                "steps": steps,
                "size": size,
                "seed": seed,
            },
        )

    def unload(self) -> None:
        """Free UNet, VAE, TextEncoder, and CLIP guidance engine from GPU."""
        del self.unet
        del self.vae
        del self.text_encoder
        del self.clip_engine
        flush_gpu()

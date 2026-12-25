"""Bonus Module I: Local Masked Image Editing via Blended Latent Diffusion."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult, load_pretrained_with_fallback
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


def _pil_to_tensor_neg1_pos1(img: Any, size: int, device: str) -> torch.Tensor:
    from PIL import Image

    resized = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor * 2.0 - 1.0


def _tensor_to_pil(tensor_neg1_pos1: torch.Tensor) -> Any:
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


def composite_with_feathered_mask(
    orig_img: Any,
    edited_img: Any,
    mask_arr: np.ndarray,
    feather_radius: int = 8,
) -> Any:
    """Blend ``edited_img`` over ``orig_img`` using a binary [H, W] mask and Gaussian feathering.

    Values > 0.5 in ``mask_arr`` denote the edited region; 0 denotes preserved background.
    """
    from PIL import Image, ImageFilter

    mask_u8 = ((np.asarray(mask_arr, dtype=np.float32) > 0.5).astype(np.uint8)) * 255
    mask_pil = Image.fromarray(mask_u8, mode="L")
    if mask_pil.size != orig_img.size:
        mask_pil = mask_pil.resize(orig_img.size, Image.Resampling.NEAREST)
    if edited_img.size != orig_img.size:
        edited_img = edited_img.resize(orig_img.size, Image.Resampling.LANCZOS)

    if feather_radius > 0:
        soft_mask = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather_radius))
    else:
        soft_mask = mask_pil
    return Image.composite(edited_img, orig_img, soft_mask)


class LocalImageEditor:
    """Blended Latent Diffusion editor preserving unmasked background regions."""

    def __init__(
        self,
        sd_primary: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        sd_fallback: str = "sd-legacy/stable-diffusion-v1-5",
        device: Optional[str] = None,
    ) -> None:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = device or get_device()
        half_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.unet, self.loaded_repo = load_pretrained_with_fallback(
            lambda rid: UNet2DConditionModel.from_pretrained(rid, subfolder="unet", torch_dtype=half_dtype),
            sd_primary,
            sd_fallback,
        )
        self.unet = self.unet.to(self.device).eval()
        if hasattr(self.unet, "set_attention_slice"):
            self.unet.set_attention_slice("auto")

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
    def _encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(
            [text],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        return self.text_encoder(tokens)[0]

    @torch.no_grad()
    def edit(
        self,
        source_image: Any,
        mask_image: Any,
        edit_prompt: str,
        size: int = 512,
        steps: int = 35,
        strength: float = 0.95,
        cfg_scale: float = 9.0,
        feather_radius: int = 8,
        use_negative_prompt: bool = True,
        seed: int = 42,
    ) -> GenerationResult:
        """Edit only the white mask region (255) while preserving black background (0)."""
        from PIL import Image

        seed_everything(seed)
        orig_resized = source_image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        mask_resized = mask_image.convert("L").resize((size, size), Image.Resampling.NEAREST)

        mask_arr = (np.asarray(mask_resized, dtype=np.float32) > 127.5).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_arr).view(1, 1, size, size).to(self.device)
        mask_lat = F.interpolate(mask_tensor, size=(size // 8, size // 8), mode="nearest").to(self.unet.dtype)

        neg_text = PromptOptimizer.DEFAULT_NEGATIVE_PROMPT if use_negative_prompt else ""
        uncond_emb = self._encode_text(neg_text)
        cond_emb = self._encode_text(edit_prompt)
        emb_pair = torch.cat([uncond_emb, cond_emb], dim=0)

        scaling_factor = float(getattr(self.vae.config, "scaling_factor", 0.18215))

        with VRAMTracker(self.device) as tracker:
            src_t = _pil_to_tensor_neg1_pos1(orig_resized, size, self.device)
            z_orig = self.vae.encode(src_t).latent_dist.sample() * scaling_factor
            z_orig = z_orig.to(self.unet.dtype)

            self.scheduler.set_timesteps(steps, device=self.device)
            timesteps = self.scheduler.timesteps
            init_idx = min(len(timesteps) - 1, max(0, int(round(steps * (1.0 - strength)))))
            active_timesteps = timesteps[init_idx:]

            gen = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(z_orig.shape, generator=gen, device=self.device, dtype=self.unet.dtype)
            bg_noise = torch.randn(z_orig.shape, generator=gen, device=self.device, dtype=self.unet.dtype)
            z_init_base = z_orig * (1.0 - mask_lat) if strength >= 0.90 else z_orig
            latents = self.scheduler.add_noise(z_init_base, noise, active_timesteps[:1])

            for i, t in enumerate(active_timesteps):
                lat_in = self.scheduler.scale_model_input(latents, t)
                pred = self.unet(torch.cat([lat_in, lat_in], dim=0), t, encoder_hidden_states=emb_pair).sample
                eps_u, eps_c = pred.chunk(2)
                eps = eps_u + cfg_scale * (eps_c - eps_u)
                latents = self.scheduler.step(eps, t, latents).prev_sample

                # Blend background latent with consistently noised original latent at t_{i+1}
                if i + 1 < len(active_timesteps):
                    next_t = active_timesteps[i + 1 : i + 2]
                    z_bg = self.scheduler.add_noise(z_orig, bg_noise, next_t)
                else:
                    z_bg = z_orig
                latents = mask_lat * latents + (1.0 - mask_lat) * z_bg

            decoded = self.vae.decode(latents.float() / scaling_factor).sample
            raw_edited = _tensor_to_pil(decoded)

            # Gaussian-feathered pixel composite outside mask for crisp unmasked preservation
            final_image = composite_with_feathered_mask(
                orig_resized, raw_edited, mask_arr, feather_radius=feather_radius
            )

        return GenerationResult(
            image=final_image,
            model_name="Blended Latent Diffusion Editor",
            prompt=edit_prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=[],
            metadata={
                "sd_repo": self.loaded_repo,
                "strength": strength,
                "cfg_scale": cfg_scale,
                "steps": steps,
                "feather_radius": feather_radius,
                "mask_coverage": round(float(mask_arr.mean()), 4),
                "seed": seed,
            },
        )

    def unload(self) -> None:
        """Free UNet, VAE, and TextEncoder from GPU memory."""
        del self.unet
        del self.vae
        del self.text_encoder
        flush_gpu()

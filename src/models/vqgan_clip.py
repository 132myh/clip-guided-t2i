"""Model A: VQGAN + CLIP iterative latent optimization generator."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.guidance.clip_losses import CLIPGuidanceEngine
from src.guidance.prompt_optimizer import PromptOptimizer
from src.models.base import GenerationResult, load_pretrained_with_fallback
from src.utils.memory import VRAMTracker, flush_gpu, get_device, seed_everything


def _tensor_to_pil(tensor_01: torch.Tensor) -> Any:
    from PIL import Image

    arr = (
        tensor_01.detach()
        .clamp(0.0, 1.0)[0]
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return Image.fromarray(arr)


class VQGANCLIPGenerator:
    """Optimizes a discrete VQGAN latent tensor directly using explicit CLIP gradients."""

    def __init__(
        self,
        vqgan_primary: str = "CompVis/ldm-text2im-large-256",
        vqgan_primary_subfolder: str = "vqvae",
        vqgan_primary_range: str = "minus_one_to_one",
        vqgan_fallback: str = "amused/amused-256",
        vqgan_fallback_subfolder: str = "vqvae",
        vqgan_fallback_range: str = "zero_to_one",
        clip_backbones: Sequence[Tuple[str, str]] = (("ViT-B-32", "openai"),),
        device: Optional[str] = None,
    ) -> None:
        from diffusers import VQModel

        self.device = device or get_device()
        self.clip_engine = CLIPGuidanceEngine(backbones=clip_backbones, device=self.device)

        try:
            self.vqvae, self.loaded_repo = load_pretrained_with_fallback(
                lambda repo_id: VQModel.from_pretrained(
                    repo_id, subfolder=vqgan_primary_subfolder, torch_dtype=torch.float32
                ),
                primary_id=vqgan_primary,
                fallback_id=None,
            )
            self.output_range = vqgan_primary_range
        except Exception:
            self.vqvae = VQModel.from_pretrained(
                vqgan_fallback, subfolder=vqgan_fallback_subfolder, torch_dtype=torch.float32
            )
            self.loaded_repo = vqgan_fallback
            self.output_range = vqgan_fallback_range

        self.vqvae = self.vqvae.to(self.device).eval()
        for p in self.vqvae.parameters():
            p.requires_grad_(False)

        block_channels = getattr(self.vqvae.config, "block_out_channels", (128, 256, 256, 512))
        self.downsample_factor = 2 ** max(1, len(block_channels) - 1)
        self.latent_channels = int(getattr(self.vqvae.config, "latent_channels", 3))

    def _decode_to_01(self, z: torch.Tensor) -> torch.Tensor:
        try:
            decoded = self.vqvae.decode(z, force_not_quantize=False).sample
        except TypeError:
            decoded = self.vqvae.decode(z).sample

        if self.output_range == "minus_one_to_one":
            return (decoded + 1.0) / 2.0
        return decoded

    def _init_latent(self, size: int) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float]:
        lat_h = max(4, size // self.downsample_factor)
        lat_w = max(4, size // self.downsample_factor)

        quantize = getattr(self.vqvae, "quantize", None)
        emb_weight = getattr(getattr(quantize, "embedding", None), "weight", None)

        if emb_weight is not None and emb_weight.shape[1] == self.latent_channels:
            num_entries = emb_weight.shape[0]
            rand_idx = torch.randint(0, num_entries, (lat_h * lat_w,), device=self.device)
            z_init = (
                emb_weight[rand_idx]
                .view(1, lat_h, lat_w, self.latent_channels)
                .permute(0, 3, 1, 2)
                .contiguous()
                .clone()
                .float()
            )
            z_init = F.avg_pool2d(z_init, kernel_size=3, stride=1, padding=1)
            emb_std = float(emb_weight.detach().float().std().item())
            z_min = emb_weight.detach().min(dim=0).values.view(1, -1, 1, 1).to(self.device)
            z_max = emb_weight.detach().max(dim=0).values.view(1, -1, 1, 1).to(self.device)
            return z_init, z_min, z_max, emb_std

        z_init = torch.randn(1, self.latent_channels, lat_h, lat_w, device=self.device) * 0.35
        z_init = F.avg_pool2d(z_init, kernel_size=3, stride=1, padding=1)
        return z_init, None, None, 0.35

    def generate(
        self,
        prompt: str,
        size: int = 256,
        steps: int = 200,
        lr: float = 0.15,
        loss_type: str = "spherical_cutouts_tv",
        num_cutouts: int = 16,
        tv_weight: float = 0.005,
        range_weight: float = 0.05,
        neg_weight: float = 0.3,
        use_negative_prompt: bool = True,
        use_prompt_ensemble: bool = False,
        seed: int = 42,
        save_snapshots_every: int = 0,
    ) -> GenerationResult:
        """Iteratively optimize VQGAN latent code z against explicit CLIP guidance loss."""
        seed_everything(seed)

        if use_prompt_ensemble:
            pos_prompts, weights = PromptOptimizer.build_prompt_ensemble(prompt)
        else:
            pos_prompts, weights = [prompt], [1.0]

        neg_prompts = [PromptOptimizer.DEFAULT_NEGATIVE_PROMPT] if use_negative_prompt else None
        text_bundle = self.clip_engine.encode_prompts(
            pos_prompts, weights=weights, negative_prompts=neg_prompts
        )

        z, z_min, z_max, emb_std = self._init_latent(size)
        eff_lr = lr * min(1.0, max(0.25, emb_std / 0.45))
        z = z.detach().requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=eff_lr)

        history: List[Dict[str, Any]] = []
        snapshots: List[Tuple[int, Any]] = []

        with VRAMTracker(self.device) as tracker:
            for step in range(1, steps + 1):
                # Smooth cosine learning rate decay down to 20% of initial lr
                decay = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
                for group in optimizer.param_groups:
                    group["lr"] = eff_lr * decay

                optimizer.zero_grad(set_to_none=True)
                img_01 = self._decode_to_01(z)
                if img_01.shape[-2:] != (size, size):
                    img_01 = F.interpolate(img_01, size=(size, size), mode="bilinear", align_corners=False)

                total_loss, loss_parts = self.clip_engine.compute_loss(
                    img_01,
                    text_bundle=text_bundle,
                    loss_type=loss_type,
                    use_cutouts=(num_cutouts > 1),
                    num_cutouts=num_cutouts,
                    tv_weight=tv_weight,
                    range_weight=range_weight,
                    neg_weight=neg_weight,
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([z], max_norm=2.0)
                optimizer.step()

                if z_min is not None and z_max is not None:
                    with torch.no_grad():
                        z.clamp_(z_min, z_max)

                loss_parts["step"] = step
                history.append(loss_parts)

                if save_snapshots_every > 0 and (
                    step == 1 or step % save_snapshots_every == 0 or step == steps
                ):
                    snapshots.append((step, _tensor_to_pil(img_01)))

            with torch.no_grad():
                final_01 = self._decode_to_01(z)
                if final_01.shape[-2:] != (size, size):
                    final_01 = F.interpolate(final_01, size=(size, size), mode="bilinear", align_corners=False)
                final_image = _tensor_to_pil(final_01)

        return GenerationResult(
            image=final_image,
            model_name="VQGAN+CLIP",
            prompt=prompt,
            latency_sec=tracker.latency_sec,
            peak_vram_gb=tracker.peak_vram_gb,
            history=history,
            metadata={
                "vqgan_repo": self.loaded_repo,
                "loss_type": loss_type,
                "steps": steps,
                "effective_lr": round(eff_lr, 5),
                "size": size,
                "num_cutouts": num_cutouts,
                "seed": seed,
                "snapshots": snapshots,
            },
        )

    def unload(self) -> None:
        """Free VQGAN and CLIP weights from GPU memory."""
        del self.vqvae
        del self.clip_engine
        flush_gpu()

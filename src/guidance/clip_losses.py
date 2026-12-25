"""CLIP alignment losses, regularizers, and multi-backbone guidance engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.guidance.cutouts import MakeCutouts

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def cosine_distance_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
    """Compute mean 1 - cosine_similarity between normalized embeddings."""
    return (1.0 - (img_emb * txt_emb).sum(dim=-1)).mean()


def spherical_distance_loss(img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
    """Compute geodesic spherical distance 2 * arcsin^2(||u - v|| / 2) on S^{d-1}."""
    chord = (img_emb - txt_emb).norm(dim=-1).div(2.0).clamp(-0.999999, 0.999999)
    return chord.arcsin().pow(2).mul(2.0).mean()


def total_variation_loss(img: torch.Tensor) -> torch.Tensor:
    """Anisotropic spatial total variation regularizer suppressing high-frequency noise."""
    dy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean()
    dx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean()
    return dy + dx


def range_loss(img: torch.Tensor) -> torch.Tensor:
    """Penalize pixel excursions outside [0, 1] prior to clamping."""
    return (img - img.clamp(0.0, 1.0)).pow(2).mean()


class CLIPGuidanceEngine(nn.Module):
    """Frozen single or ensemble OpenCLIP guidance scorer supporting 4 loss modes."""

    def __init__(
        self,
        backbones: Sequence[Tuple[str, str]] = (("ViT-B-32", "openai"),),
        device: str = "cuda",
    ) -> None:
        super().__init__()
        import open_clip

        self.device = device
        self.models: nn.ModuleList = nn.ModuleList()
        self.tokenizers: List[Any] = []
        self.backbone_names: List[str] = []
        self.cutouts = MakeCutouts(cut_size=224).to(device)

        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        self.register_buffer("clip_mean", mean)
        self.register_buffer("clip_std", std)

        for arch, pretrained in backbones:
            model, _, _ = open_clip.create_model_and_transforms(
                arch, pretrained=pretrained, device=device
            )
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.models.append(model)
            self.tokenizers.append(open_clip.get_tokenizer(arch))
            self.backbone_names.append(f"{arch}:{pretrained}")

    @torch.no_grad()
    def encode_prompts(
        self,
        positive_prompts: Sequence[str],
        weights: Optional[Sequence[float]] = None,
        negative_prompts: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Encode positive (weighted ensemble) and optional negative prompts per backbone."""
        if not positive_prompts:
            raise ValueError("positive_prompts cannot be empty")

        if weights is None:
            w_tensor = torch.ones(len(positive_prompts), device=self.device)
        else:
            w_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)
        w_tensor = w_tensor / w_tensor.sum().clamp(min=1e-8)

        bundle: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, model, tokenizer in zip(self.backbone_names, self.models, self.tokenizers):
            pos_tokens = tokenizer(list(positive_prompts)).to(self.device)
            pos_emb = model.encode_text(pos_tokens).float()
            pos_emb = F.normalize(pos_emb, dim=-1)
            pos_agg = F.normalize((pos_emb * w_tensor.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1)

            entry: Dict[str, torch.Tensor] = {"pos": pos_agg}
            if negative_prompts:
                neg_tokens = tokenizer(list(negative_prompts)).to(self.device)
                neg_emb = model.encode_text(neg_tokens).float()
                neg_emb = F.normalize(neg_emb, dim=-1)
                entry["neg"] = F.normalize(neg_emb.mean(dim=0, keepdim=True), dim=-1)
            bundle[name] = entry
        return bundle

    def _normalize_for_clip(self, x_01: torch.Tensor) -> torch.Tensor:
        return (x_01 - self.clip_mean) / self.clip_std

    def compute_loss(
        self,
        image_01: torch.Tensor,
        text_bundle: Dict[str, Dict[str, torch.Tensor]],
        loss_type: str = "spherical",
        use_cutouts: bool = True,
        num_cutouts: int = 16,
        tv_weight: float = 0.002,
        range_weight: float = 0.05,
        neg_weight: float = 0.3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute differentiable CLIP alignment + regularization loss on [B, 3, H, W] in [0, 1].

        Supported loss_type values:
          - 'cosine': 1 - cosine similarity (optional cutouts)
          - 'spherical': geodesic spherical distance
          - 'spherical_cutouts_tv': spherical distance + multi-scale cutouts + TV & range reg
          - 'multi_clip': averages spherical + cutouts + TV across all loaded CLIP backbones
        """
        r_loss = range_loss(image_01)
        clamped = image_01.clamp(0.0, 1.0)

        apply_cutouts = use_cutouts or loss_type in ("spherical_cutouts_tv", "multi_clip")
        if apply_cutouts and num_cutouts > 1:
            views = self.cutouts(clamped, num_cutouts=num_cutouts)
        else:
            views = F.interpolate(clamped, size=(224, 224), mode="bilinear", align_corners=False)

        clip_in = self._normalize_for_clip(views)
        dist_fn = cosine_distance_loss if loss_type == "cosine" else spherical_distance_loss

        active_count = len(self.models) if loss_type == "multi_clip" else 1
        align_losses: List[torch.Tensor] = []
        neg_penalties: List[torch.Tensor] = []

        for idx in range(active_count):
            name = self.backbone_names[idx]
            model = self.models[idx]
            img_emb = model.encode_image(clip_in).float()
            img_emb = F.normalize(img_emb, dim=-1)
            pos_emb = text_bundle[name]["pos"]
            align_losses.append(dist_fn(img_emb, pos_emb))

            if "neg" in text_bundle[name] and neg_weight > 0:
                neg_emb = text_bundle[name]["neg"]
                neg_sim = (img_emb * neg_emb).sum(dim=-1).mean()
                neg_penalties.append(neg_sim)

        align_loss = torch.stack(align_losses).mean()
        neg_loss = (
            torch.stack(neg_penalties).mean() * neg_weight
            if neg_penalties
            else image_01.new_tensor(0.0)
        )

        effective_tv = tv_weight if loss_type in ("spherical_cutouts_tv", "multi_clip") else 0.0
        tv_val = total_variation_loss(clamped) * effective_tv if effective_tv > 0 else image_01.new_tensor(0.0)
        range_val = r_loss * range_weight if range_weight > 0 else image_01.new_tensor(0.0)

        total = align_loss + neg_loss + tv_val + range_val
        metrics = {
            "total_loss": float(total.detach().item()),
            "align_loss": float(align_loss.detach().item()),
            "tv_loss": float(tv_val.detach().item()),
            "range_loss": float(range_val.detach().item()),
            "neg_loss": float(neg_loss.detach().item()),
        }
        return total, metrics

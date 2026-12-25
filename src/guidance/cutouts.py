"""Differentiable multi-scale random cutouts with affine jitter for CLIP guidance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MakeCutouts(nn.Module):
    """Sample differentiable multi-scale crops + subtle affine/noise augmentations.

    Pure PyTorch implementation using F.affine_grid + F.grid_sample so autograd
    flows cleanly back to latent vectors without extra dependencies like kornia.
    """

    def __init__(
        self,
        cut_size: int = 224,
        cut_power: float = 1.0,
        noise_fac: float = 0.05,
        max_angle_deg: float = 8.0,
    ) -> None:
        super().__init__()
        self.cut_size = cut_size
        self.cut_power = cut_power
        self.noise_fac = noise_fac
        self.max_angle_rad = max_angle_deg * (3.141592653589793 / 180.0)

    def forward(self, image: torch.Tensor, num_cutouts: int = 16) -> torch.Tensor:
        """Generate [num_cutouts * B, C, cut_size, cut_size] crops preserving gradients."""
        b, c, h, w = image.shape
        max_side = min(h, w)
        min_side = min(max_side, self.cut_size)

        # Always include one full-frame resized view so global composition stays coherent
        cutouts = [
            F.interpolate(
                image,
                size=(self.cut_size, self.cut_size),
                mode="bilinear",
                align_corners=False,
            )
        ]

        device = image.device
        dtype = image.dtype

        for _ in range(max(0, num_cutouts - 1)):
            rand_u = torch.rand(1, device=device).item() ** self.cut_power
            crop_side = int(rand_u * (max_side - min_side) + min_side)
            crop_side = max(16, min(crop_side, max_side))

            offset_y = int(torch.randint(0, max(1, h - crop_side + 1), (1,)).item())
            offset_x = int(torch.randint(0, max(1, w - crop_side + 1), (1,)).item())
            crop = image[:, :, offset_y : offset_y + crop_side, offset_x : offset_x + crop_side]
            resized = F.interpolate(
                crop,
                size=(self.cut_size, self.cut_size),
                mode="bilinear",
                align_corners=False,
            )

            # Mild differentiable rotation/scale jitter via grid_sample
            angle = (torch.rand(b, device=device, dtype=dtype) * 2 - 1) * self.max_angle_rad
            scale = 1.0 + (torch.rand(b, device=device, dtype=dtype) * 0.08 - 0.04)
            cos_a = torch.cos(angle) / scale
            sin_a = torch.sin(angle) / scale
            zeros = torch.zeros_like(cos_a)
            theta = torch.stack(
                [
                    torch.stack([cos_a, -sin_a, zeros], dim=-1),
                    torch.stack([sin_a, cos_a, zeros], dim=-1),
                ],
                dim=1,
            )
            grid = F.affine_grid(theta, resized.size(), align_corners=False)
            warped = F.grid_sample(
                resized,
                grid,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=False,
            )
            cutouts.append(warped)

        batch = torch.cat(cutouts, dim=0)
        if self.noise_fac > 0:
            noise_scale = batch.new_empty([batch.shape[0], 1, 1, 1]).uniform_(0, self.noise_fac)
            batch = batch + noise_scale * torch.randn_like(batch)
        return batch.clamp(0.0, 1.0)

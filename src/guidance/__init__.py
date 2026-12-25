"""CLIP guidance losses, differentiable cutouts, and prompt optimization utilities."""

from src.guidance.clip_losses import (
    CLIPGuidanceEngine,
    cosine_distance_loss,
    range_loss,
    spherical_distance_loss,
    total_variation_loss,
)
from src.guidance.cutouts import MakeCutouts
from src.guidance.prompt_optimizer import PromptOptimizer

__all__ = [
    "CLIPGuidanceEngine",
    "MakeCutouts",
    "PromptOptimizer",
    "cosine_distance_loss",
    "range_loss",
    "spherical_distance_loss",
    "total_variation_loss",
]

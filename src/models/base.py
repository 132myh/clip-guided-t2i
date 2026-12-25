"""Shared result dataclass and resilient pretrained checkpoint loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass
class GenerationResult:
    """Standardized output container across all generation and editing engines."""

    image: Any
    model_name: str
    prompt: str
    latency_sec: float
    peak_vram_gb: float
    history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_pretrained_with_fallback(
    loader_fn: Callable[..., Any],
    primary_id: str,
    fallback_id: str | None = None,
    **kwargs: Any,
) -> tuple[Any, str]:
    """Load a HuggingFace/Diffusers artifact, falling back cleanly if primary fails."""
    try:
        return loader_fn(primary_id, **kwargs), primary_id
    except Exception as primary_err:
        if not fallback_id or fallback_id == primary_id:
            raise
        try:
            return loader_fn(fallback_id, **kwargs), fallback_id
        except Exception as fallback_err:
            raise RuntimeError(
                f"Failed loading primary '{primary_id}' ({primary_err}) "
                f"and fallback '{fallback_id}' ({fallback_err})"
            ) from fallback_err

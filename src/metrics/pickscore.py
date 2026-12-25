"""Human preference alignment scoring via PickScore (yuvalkirstain/PickScore_v1)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.utils.memory import flush_gpu, get_device


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    """Unwrap a feature tensor across transformers v4 (Tensor) and v5+ (ModelOutput)."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    last_hidden = getattr(out, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(out).__name__}")


def compute_pickscore_logits(
    text_embs: Any,
    image_embs: Any,
    logit_scale: float | torch.Tensor = 100.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute PickScore logits and softmax preference probabilities from embeddings.

    Args:
        text_embs: Tensor of shape ``[1, D]`` (or ``[D]``), or HF ModelOutput wrapper.
        image_embs: Tensor of shape ``[N, D]``, or HF ModelOutput wrapper.
        logit_scale: Positive scaling factor (typically ``model.logit_scale.exp()``).

    Returns:
        Tuple ``(scores, probs)``, each of shape ``[N]``.
    """
    text_embs = _extract_feature_tensor(text_embs)
    image_embs = _extract_feature_tensor(image_embs)

    if text_embs.ndim == 1:
        text_embs = text_embs.unsqueeze(0)
    if image_embs.ndim == 1:
        image_embs = image_embs.unsqueeze(0)

    txt_norm = F.normalize(text_embs.float(), dim=-1)
    img_norm = F.normalize(image_embs.float(), dim=-1)
    scale = float(logit_scale.item()) if isinstance(logit_scale, torch.Tensor) else float(logit_scale)
    scores = scale * (txt_norm @ img_norm.T).squeeze(0)
    probs = torch.softmax(scores, dim=0)
    return scores, probs


class PickScoreEvaluator:
    """Lazy-loading PickScore human preference evaluator built on CLIP ViT-H/14."""

    DEFAULT_MODEL = "yuvalkirstain/PickScore_v1"
    DEFAULT_PROCESSOR = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        processor_id: str = DEFAULT_PROCESSOR,
        device: Optional[str] = None,
    ) -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device or get_device()
        self.model_id = model_id
        self.processor_id = processor_id
        self.processor: Any = AutoProcessor.from_pretrained(processor_id)
        self.model: Any = AutoModel.from_pretrained(model_id).eval().to(self.device)

    @torch.no_grad()
    def rank_images(self, images: Sequence[Any], prompt: str) -> Tuple[List[float], List[float]]:
        """Score and rank candidate PIL images for ``prompt`` using PickScore."""
        if not images:
            raise ValueError("images must contain at least one PIL image")

        rgb_images = [im.convert("RGB") for im in images]
        image_inputs = self.processor(
            images=rgb_images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        text_inputs = self.processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)

        image_embs = _extract_feature_tensor(self.model.get_image_features(**image_inputs))
        text_embs = _extract_feature_tensor(self.model.get_text_features(**text_inputs))
        scale = self.model.logit_scale.exp()
        scores, probs = compute_pickscore_logits(text_embs, image_embs, logit_scale=scale)
        return [round(float(s), 4) for s in scores.tolist()], [round(float(p), 4) for p in probs.tolist()]

    def compute_score(self, image: Any, prompt: str) -> float:
        """Compute scalar PickScore logit for a single (image, prompt) pair."""
        scores, _ = self.rank_images([image], prompt)
        return scores[0]

    def unload(self) -> None:
        """Release PickScore weights from GPU memory."""
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        flush_gpu()

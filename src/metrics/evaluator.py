"""Independent evaluation suite avoiding guidance-model overfitting (Goodhart's Law)."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.memory import flush_gpu, get_device


class _AestheticMLP(nn.Module):
    """LAION Aesthetic Predictor v2 MLP head matching sac+logos+ava1-l14-linearMSE.pth."""

    def __init__(self, input_size: int = 768) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _download_url_atomic(url: str, dest: Path, timeout: float = 20.0) -> Path:
    """Download ``url`` into ``dest`` atomically with a network timeout."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=dest.suffix, dir=str(dest.parent))
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = resp.read()
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_name, dest)
        return dest
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


class IndependentEvaluator:
    """Evaluates text-image alignment, aesthetics, human preference, and edit fidelity.

    Uses OpenCLIP ViT-L-14 (strictly separate from ViT-B-32 / ViT-B-16 guidance models)
    so optimization loops are never evaluated by their own surrogate objective.
    """

    DEFAULT_AESTHETIC_FILENAME = "sac+logos+ava1-l14-linearMSE.pth"
    DEFAULT_AESTHETIC_HF_REPO = "ttj/sac-logos-ava1-l14-linearMSE"
    DEFAULT_AESTHETIC_URLS = (
        "https://huggingface.co/ttj/sac-logos-ava1-l14-linearMSE/resolve/main/sac+logos+ava1-l14-linearMSE.pth",
        "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
        "sac+logos+ava1-l14-linearMSE.pth",
    )

    def __init__(
        self,
        clip_backbone: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        aesthetic_weights_url: Optional[str] = None,
        aesthetic_weights_urls: Optional[Sequence[str]] = None,
        aesthetic_weights_path: Optional[str | Path] = None,
        aesthetic_weights_hf_repo: Optional[str] = DEFAULT_AESTHETIC_HF_REPO,
        aesthetic_weights_hf_filename: str = DEFAULT_AESTHETIC_FILENAME,
        cache_dir: Optional[str | Path] = None,
        enable_pickscore: bool = False,
        pickscore_model: str = "yuvalkirstain/PickScore_v1",
        pickscore_processor: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        device: Optional[str] = None,
    ) -> None:
        import open_clip

        self.device = device or get_device()
        self.clip_backbone = clip_backbone
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_backbone, pretrained=clip_pretrained, device=self.device
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(clip_backbone)

        urls: List[str] = list(aesthetic_weights_urls) if aesthetic_weights_urls else []
        if aesthetic_weights_url and aesthetic_weights_url not in urls:
            urls.append(aesthetic_weights_url)
        if not urls:
            urls = list(self.DEFAULT_AESTHETIC_URLS)

        self.aesthetic_mlp: Optional[_AestheticMLP] = None
        self.aesthetic_mode = "zero_shot_fallback"
        self._load_aesthetic_head(
            urls=urls,
            cache_dir=Path(cache_dir or os.path.expanduser("~/.cache/clip_t2i")),
            local_path=aesthetic_weights_path,
            hf_repo=aesthetic_weights_hf_repo,
            hf_filename=aesthetic_weights_hf_filename,
        )
        self._lpips_model: Any = None
        self.enable_pickscore = enable_pickscore
        self.pickscore_model = pickscore_model
        self.pickscore_processor = pickscore_processor
        self._pickscore_evaluator: Any = None

    @classmethod
    def _resolve_aesthetic_weights(
        cls,
        cache_dir: Path,
        urls: Sequence[str],
        local_path: Optional[str | Path] = None,
        hf_repo: Optional[str] = DEFAULT_AESTHETIC_HF_REPO,
        hf_filename: str = DEFAULT_AESTHETIC_FILENAME,
    ) -> Optional[Path]:
        """Resolve LAION Aesthetic weights with local -> cache -> HF Hub -> URL fallback."""
        # 1. Explicit local path or environment variable override
        for candidate in (local_path, os.environ.get("CLIP_T2I_AESTHETIC_WEIGHTS")):
            if candidate:
                p = Path(candidate).expanduser()
                if p.is_file():
                    return p

        # 2. Local cache hit
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / hf_filename
        if cached.is_file():
            return cached

        # 3. HuggingFace Hub download (respects HF_ENDPOINT mirror automatically)
        if hf_repo:
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    repo_id=hf_repo,
                    filename=hf_filename,
                    local_dir=str(cache_dir),
                )
                dp = Path(downloaded)
                if dp.is_file():
                    return dp
            except Exception:
                pass

        # 4. Direct HTTP URLs (HF resolve first, GitHub raw fallback)
        for url in urls:
            try:
                return _download_url_atomic(url, cached, timeout=20.0)
            except Exception:
                continue

        return None

    def _load_aesthetic_head(
        self,
        urls: Sequence[str],
        cache_dir: Path,
        local_path: Optional[str | Path] = None,
        hf_repo: Optional[str] = DEFAULT_AESTHETIC_HF_REPO,
        hf_filename: str = DEFAULT_AESTHETIC_FILENAME,
    ) -> None:
        weights_path = self._resolve_aesthetic_weights(
            cache_dir=cache_dir,
            urls=urls,
            local_path=local_path,
            hf_repo=hf_repo,
            hf_filename=hf_filename,
        )
        if weights_path is None:
            self.aesthetic_mlp = None
            self.aesthetic_mode = "zero_shot_fallback"
            return

        try:
            mlp = _AestheticMLP(768).to(self.device)
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            mlp.load_state_dict(state)
            mlp.eval()
            self.aesthetic_mlp = mlp
            self.aesthetic_mode = "laion_mlp_v2"
        except Exception:
            try:
                mlp = _AestheticMLP(768).to(self.device)
                state = torch.load(weights_path, map_location=self.device)
                mlp.load_state_dict(state)
                mlp.eval()
                self.aesthetic_mlp = mlp
                self.aesthetic_mode = "laion_mlp_v2"
            except Exception:
                self.aesthetic_mlp = None
                self.aesthetic_mode = "zero_shot_fallback"

    def _ensure_pickscore(self) -> Any:
        if self._pickscore_evaluator is None:
            from src.metrics.pickscore import PickScoreEvaluator

            self._pickscore_evaluator = PickScoreEvaluator(
                model_id=self.pickscore_model,
                processor_id=self.pickscore_processor,
                device=self.device,
            )
        return self._pickscore_evaluator

    @torch.no_grad()
    def _encode_image(self, image: Any) -> torch.Tensor:
        img_t = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        return F.normalize(self.model.encode_image(img_t).float(), dim=-1)

    @torch.no_grad()
    def _encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text]).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)

    @torch.no_grad()
    def compute_clip_score(self, image: Any, prompt: str) -> Dict[str, float]:
        """Return standard CLIPScore (2.5 * max(cos, 0) * 100) and raw cosine similarity."""
        img_e = self._encode_image(image)
        txt_e = self._encode_text(prompt)
        cos = float((img_e * txt_e).sum(dim=-1).item())
        clip_score = 2.5 * max(cos, 0.0) * 100.0
        return {
            "clip_score": round(clip_score, 3),
            "raw_clip_cosine": round(cos, 4),
        }

    @torch.no_grad()
    def compute_aesthetic_score(self, image: Any) -> float:
        """Predict aesthetic quality on an approximate 1–10 scale."""
        img_e = self._encode_image(image)
        if self.aesthetic_mlp is not None:
            score = float(self.aesthetic_mlp(img_e).squeeze().item())
            return round(score, 3)

        pos_e = self._encode_text("an aesthetically pleasing, high quality masterpiece photograph")
        neg_e = self._encode_text("a blurry, distorted, ugly low quality image")
        diff = float(((img_e * pos_e).sum() - (img_e * neg_e).sum()).item())
        return round(float(np.clip(5.5 + diff * 15.0, 1.0, 10.0)), 3)

    @torch.no_grad()
    def compute_pick_score(self, image: Any, prompt: str) -> float:
        """Compute human preference PickScore logit (loads ViT-H/14 lazily)."""
        return self._ensure_pickscore().compute_score(image, prompt)

    @torch.no_grad()
    def compute_unmasked_lpips(self, orig_img: Any, edited_img: Any, mask_img: Any) -> float:
        """Measure perceptual drift strictly outside the white edit mask (lower = better)."""
        import lpips
        from PIL import Image

        if self._lpips_model is None:
            self._lpips_model = lpips.LPIPS(net="alex").to(self.device).eval()

        size = (256, 256)
        orig_np = np.asarray(orig_img.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        edit_np = np.asarray(edited_img.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        mask_np = (
            np.asarray(mask_img.convert("L").resize(size, Image.Resampling.NEAREST), dtype=np.float32) > 127.5
        )[..., None]

        edit_bg_only = np.where(mask_np, orig_np, edit_np)

        t_orig = torch.from_numpy(orig_np * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t_edit = torch.from_numpy(edit_bg_only * 2.0 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        val = float(self._lpips_model(t_orig, t_edit).squeeze().item())
        return round(val, 5)

    def evaluate_generation(self, image: Any, prompt: str) -> Dict[str, Any]:
        """Compute full alignment + aesthetic (+ optional PickScore) report."""
        clip_metrics = self.compute_clip_score(image, prompt)
        aesthetic = self.compute_aesthetic_score(image)
        result: Dict[str, Any] = {
            **clip_metrics,
            "aesthetic_score": aesthetic,
            "judge_backbone": self.clip_backbone,
            "aesthetic_mode": self.aesthetic_mode,
        }
        if self.enable_pickscore:
            result["pick_score"] = self.compute_pick_score(image, prompt)
        return result

    def evaluate_edit(
        self,
        orig_img: Any,
        edited_img: Any,
        mask_img: Any,
        orig_prompt: str,
        edit_prompt: str,
    ) -> Dict[str, Any]:
        """Evaluate local editing alignment gain and unmasked background LPIPS fidelity."""
        before_target = self.compute_clip_score(orig_img, edit_prompt)["clip_score"]
        after_target = self.compute_clip_score(edited_img, edit_prompt)["clip_score"]
        aesthetic = self.compute_aesthetic_score(edited_img)
        bg_lpips = self.compute_unmasked_lpips(orig_img, edited_img, mask_img)
        return {
            "orig_clip_to_edit_prompt": before_target,
            "edited_clip_to_edit_prompt": after_target,
            "clip_score_gain": round(after_target - before_target, 3),
            "aesthetic_score": aesthetic,
            "unmasked_lpips": bg_lpips,
            "orig_prompt": orig_prompt,
        }

    def unload(self) -> None:
        """Release judge CLIP model, optional LPIPS weights, and optional PickScore."""
        del self.model
        if self.aesthetic_mlp is not None:
            del self.aesthetic_mlp
            self.aesthetic_mlp = None
        if self._lpips_model is not None:
            del self._lpips_model
            self._lpips_model = None
        if self._pickscore_evaluator is not None:
            self._pickscore_evaluator.unload()
            self._pickscore_evaluator = None
        flush_gpu()

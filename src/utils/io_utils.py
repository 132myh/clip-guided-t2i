"""Atomic JSON/YAML I/O, checkpoint management, grids, masks, and synthetic sketches."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create directory if absent and return its Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_json(path: str | Path) -> Any:
    """Load a JSON file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Atomically write JSON via temporary file + os.replace to prevent Drive corruption."""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return target


def resolve_project_paths(config_path: str | Path = "configs/default_config.yaml") -> Tuple[Path, Dict[str, Any], Path]:
    """Resolve project root, parsed config, and writable results directory.

    Environment variable overrides:
      - ``CLIP_T2I_ROOT``: overrides ``project_root`` from config.
      - ``CLIP_T2I_RESULTS_DIR``: overrides ``results_dir`` from config.
    """
    cfg_file = Path(config_path).resolve()
    default_root = cfg_file.parent.parent if cfg_file.parent.name == "configs" else Path.cwd()
    cfg = load_yaml(cfg_file)

    env_root = os.environ.get("CLIP_T2I_ROOT")
    if env_root:
        project_root = Path(env_root).expanduser().resolve()
    else:
        cfg_root = cfg.get("project_root", ".")
        root_candidate = Path(str(cfg_root)).expanduser()
        project_root = root_candidate.resolve() if root_candidate.is_absolute() else (default_root / root_candidate).resolve()

    env_results = os.environ.get("CLIP_T2I_RESULTS_DIR")
    results_cfg = env_results or cfg.get("results_dir", "results")
    results_candidate = Path(str(results_cfg)).expanduser()
    results_path = results_candidate if results_candidate.is_absolute() else (project_root / results_candidate)
    results_dir = ensure_dir(results_path)
    return project_root, cfg, results_dir


def to_relative_posix(path: str | Path, root: str | Path) -> str:
    """Convert a path under ``root`` into a portable POSIX relative path string."""
    p = Path(path).resolve()
    r = Path(root).resolve()
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_artifact_path(path_str: str | Path, root: str | Path) -> Path:
    """Resolve a stored relative or absolute artifact path against ``root``."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (Path(root).resolve() / p).resolve()


class CheckpointManager:
    """Key-indexed atomic JSON checkpoint store enabling resumable Colab runs."""

    def __init__(self, json_path: str | Path) -> None:
        self.json_path = Path(json_path)
        ensure_dir(self.json_path.parent)
        self._records: Dict[str, Dict[str, Any]] = {}
        if self.json_path.exists():
            loaded = load_json(self.json_path)
            if isinstance(loaded, dict):
                self._records = loaded

    def has_record(self, key: str) -> bool:
        """Return True if a completed record exists for key."""
        return key in self._records

    def get_record(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single stored record or None."""
        return self._records.get(key)

    def add_record(self, key: str, record: Dict[str, Any]) -> None:
        """Insert or update a record and flush atomically to disk."""
        self._records[key] = record
        save_json(self._records, self.json_path)

    def get_all(self) -> Dict[str, Dict[str, Any]]:
        """Return shallow copy of all stored records."""
        return dict(self._records)


def make_comparison_grid(
    images: Sequence[Any],
    titles: Optional[Sequence[str]] = None,
    cols: int = 3,
    cell_size: Tuple[int, int] = (384, 384),
    padding: int = 16,
    header_height: int = 44,
) -> Any:
    """Assemble PIL images with crisp top captions into a single comparison grid."""
    from PIL import Image, ImageDraw, ImageFont

    if not images:
        raise ValueError("images must contain at least one PIL.Image")

    cols = max(1, min(cols, len(images)))
    rows = math.ceil(len(images) / cols)
    w, h = cell_size
    total_w = cols * w + (cols + 1) * padding
    total_h = rows * (h + header_height) + (rows + 1) * padding
    canvas = Image.new("RGB", (total_w, total_h), color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        x0 = padding + c * (w + padding)
        y0 = padding + r * (h + header_height + padding)

        if titles and idx < len(titles):
            caption = str(titles[idx])[:52]
            draw.text((x0 + 4, y0 + 12), caption, fill=(25, 28, 35), font=font)

        resized = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, y0 + header_height))
        draw.rectangle(
            [x0, y0 + header_height, x0 + w - 1, y0 + header_height + h - 1],
            outline=(210, 214, 222),
            width=1,
        )

    return canvas


def create_region_mask(size: Tuple[int, int], region: str = "center_box") -> Any:
    """Generate a binary L-mode mask (white=255 edit region, black=0 preserve region)."""
    from PIL import Image, ImageDraw

    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    if region == "center_box":
        draw.rectangle([int(w * 0.25), int(h * 0.28), int(w * 0.75), int(h * 0.78)], fill=255)
    elif region == "top_half":
        draw.rectangle([0, 0, w, int(h * 0.48)], fill=255)
    elif region == "bottom_half":
        draw.rectangle([0, int(h * 0.52), w, h], fill=255)
    elif region == "left_half":
        draw.rectangle([0, 0, int(w * 0.48), h], fill=255)
    elif region == "right_half":
        draw.rectangle([int(w * 0.52), 0, w, h], fill=255)
    else:
        raise ValueError(f"Unsupported mask region: {region}")

    return mask


def create_synthetic_sketch(sketch_type: str = "house", size: int = 512) -> Any:
    """Create reproducible white-on-black scribble images for automated sketch benchmarks."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    s = size
    lw = max(4, size // 96)
    white = (255, 255, 255)

    if sketch_type == "house":
        # Cabin body, pitched roof, door, windows, pine trees & horizon
        draw.rectangle([int(0.28 * s), int(0.45 * s), int(0.72 * s), int(0.82 * s)], outline=white, width=lw)
        draw.polygon([(int(0.22 * s), int(0.45 * s)), (int(0.50 * s), int(0.22 * s)), (int(0.78 * s), int(0.45 * s))], outline=white, width=lw)
        draw.rectangle([int(0.45 * s), int(0.60 * s), int(0.55 * s), int(0.82 * s)], outline=white, width=lw)
        draw.rectangle([int(0.33 * s), int(0.53 * s), int(0.41 * s), int(0.61 * s)], outline=white, width=lw)
        draw.rectangle([int(0.59 * s), int(0.53 * s), int(0.67 * s), int(0.61 * s)], outline=white, width=lw)
        draw.line([(int(0.05 * s), int(0.82 * s)), (int(0.95 * s), int(0.82 * s))], fill=white, width=lw)
        draw.polygon([(int(0.10 * s), int(0.82 * s)), (int(0.17 * s), int(0.42 * s)), (int(0.24 * s), int(0.82 * s))], outline=white, width=lw)
    elif sketch_type == "cat":
        # Cat head, ears, eyes, whiskers, and shoulders
        draw.ellipse([int(0.28 * s), int(0.28 * s), int(0.72 * s), int(0.70 * s)], outline=white, width=lw)
        draw.polygon([(int(0.30 * s), int(0.36 * s)), (int(0.26 * s), int(0.14 * s)), (int(0.43 * s), int(0.29 * s))], outline=white, width=lw)
        draw.polygon([(int(0.70 * s), int(0.36 * s)), (int(0.74 * s), int(0.14 * s)), (int(0.57 * s), int(0.29 * s))], outline=white, width=lw)
        draw.ellipse([int(0.37 * s), int(0.42 * s), int(0.44 * s), int(0.49 * s)], outline=white, width=lw)
        draw.ellipse([int(0.56 * s), int(0.42 * s), int(0.63 * s), int(0.49 * s)], outline=white, width=lw)
        draw.polygon([(int(0.47 * s), int(0.53 * s)), (int(0.53 * s), int(0.53 * s)), (int(0.50 * s), int(0.57 * s))], outline=white, width=lw)
        draw.line([(int(0.22 * s), int(0.52 * s)), (int(0.36 * s), int(0.54 * s))], fill=white, width=lw)
        draw.line([(int(0.64 * s), int(0.54 * s)), (int(0.78 * s), int(0.52 * s))], fill=white, width=lw)
        draw.arc([int(0.24 * s), int(0.68 * s), int(0.76 * s), int(1.05 * s)], start=180, end=360, fill=white, width=lw)
    elif sketch_type == "mountain_sun":
        # Jagged mountain range, sun disc, and valley water line
        draw.line([(0, int(0.72 * s)), (int(0.25 * s), int(0.34 * s)), (int(0.46 * s), int(0.62 * s)), (int(0.70 * s), int(0.26 * s)), (s, int(0.72 * s))], fill=white, width=lw)
        draw.ellipse([int(0.40 * s), int(0.12 * s), int(0.56 * s), int(0.28 * s)], outline=white, width=lw)
        draw.line([(0, int(0.72 * s)), (s, int(0.72 * s))], fill=white, width=lw)
        draw.line([(int(0.18 * s), int(0.84 * s)), (int(0.82 * s), int(0.84 * s))], fill=white, width=lw)
    elif sketch_type == "sailboat":
        # Hull, mast, main sail, jib sail, horizon waves
        draw.polygon([(int(0.22 * s), int(0.68 * s)), (int(0.78 * s), int(0.68 * s)), (int(0.68 * s), int(0.80 * s)), (int(0.32 * s), int(0.80 * s))], outline=white, width=lw)
        draw.line([(int(0.50 * s), int(0.20 * s)), (int(0.50 * s), int(0.68 * s))], fill=white, width=lw)
        draw.polygon([(int(0.50 * s), int(0.22 * s)), (int(0.74 * s), int(0.63 * s)), (int(0.50 * s), int(0.63 * s))], outline=white, width=lw)
        draw.polygon([(int(0.48 * s), int(0.28 * s)), (int(0.30 * s), int(0.62 * s)), (int(0.48 * s), int(0.62 * s))], outline=white, width=lw)
        draw.line([(0, int(0.80 * s)), (s, int(0.80 * s))], fill=white, width=lw)
    else:
        raise ValueError(f"Unsupported sketch_type: {sketch_type}")

    return canvas

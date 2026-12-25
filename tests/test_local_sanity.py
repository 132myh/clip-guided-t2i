"""Repository sanity checks: syntax, schemas, clean paths, assets, and CLI help."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_python_syntax() -> None:
    py_files = [
        p for p in PROJECT_ROOT.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    ]
    assert len(py_files) >= 15, f"Expected >= 15 Python files, found {len(py_files)}"
    for file_path in py_files:
        ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))


def test_config_schema_and_no_hardcoded_drive_paths() -> None:
    cfg_path = PROJECT_ROOT / "configs" / "default_config.yaml"
    assert cfg_path.exists(), "Missing configs/default_config.yaml"
    raw = cfg_path.read_text(encoding="utf-8")
    assert "/content/drive/MyDrive/AI_CLIP_Project" not in raw

    cfg = yaml.safe_load(raw)
    for key in ("project_root", "results_dir", "models", "clip_guidance", "evaluator", "generation_defaults"):
        assert key in cfg, f"Missing config section: {key}"
    assert cfg["project_root"] == "."
    assert "sdxl_turbo" in cfg["models"]
    assert "aesthetic_weights_hf_repo" in cfg["evaluator"]
    assert "aesthetic_weights_urls" in cfg["evaluator"]
    assert "pickscore_model" in cfg["evaluator"]


def test_results_json_use_relative_paths() -> None:
    metrics_files = list((PROJECT_ROOT / "results").rglob("*.json"))
    assert len(metrics_files) >= 7
    for mf in metrics_files:
        text = mf.read_text(encoding="utf-8")
        assert "/content/drive/MyDrive/AI_CLIP_Project" not in text, f"Absolute Drive path found in {mf}"


def test_benchmarks_schema() -> None:
    bench_path = PROJECT_ROOT / "benchmarks" / "prompts_20.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    prompts = data["benchmark_prompts"]
    assert len(prompts) == 20
    ids = {p["id"] for p in prompts}
    assert len(ids) == 20

    categories: dict[str, int] = {}
    for p in prompts:
        assert p.get("prompt") and p.get("short_prompt") and isinstance(p.get("seed"), int)
        categories[p["category"]] = categories.get(p["category"], 0) + 1
    assert len(categories) == 4 and all(v == 5 for v in categories.values())

    subset = data["ablation_subset_ids"]
    assert len(subset) == 6 and set(subset).issubset(ids)
    assert len(data["editing_cases"]) == 4
    assert len(data["sketch_cases"]) == 4


def test_notebook_schema() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "Colab_Quickstart.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_showcase_assets_exist() -> None:
    required_assets = [
        "assets/cross_model_comparison.jpg",
        "assets/prompt_comparison_ui.jpg",
        "assets/local_edit_showcase.jpg",
        "assets/sketch_to_image_showcase.jpg",
        "assets/benchmark_pareto.png",
        "assets/system_architecture.png",
        "assets/examples/cottage_orig.png",
        "assets/examples/cottage_mask.png",
        "assets/examples/cat_orig.png",
        "assets/examples/cat_mask.png",
        "assets/examples/sketch_cabin.png",
        "assets/examples/sketch_mountain.png",
    ]
    for rel in required_assets:
        assert (PROJECT_ROOT / rel).is_file(), f"Missing asset: {rel}"


def test_infer_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "infer.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for model_name in ("vqgan", "ddim", "ldm", "sdxl_turbo", "edit", "sketch"):
        assert model_name in proc.stdout
    assert "--evaluate" in proc.stdout
    assert "--pickscore" in proc.stdout

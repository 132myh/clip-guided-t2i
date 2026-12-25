"""CPU unit tests for pure PyTorch, PIL, path, concurrency, and evaluator utilities."""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.guidance.clip_losses import (
    cosine_distance_loss,
    range_loss,
    spherical_distance_loss,
    total_variation_loss,
)
from src.guidance.cutouts import MakeCutouts
from src.guidance.prompt_optimizer import PromptOptimizer
from src.metrics.evaluator import IndependentEvaluator
from src.metrics.pickscore import compute_pickscore_logits
from src.models.local_editor import composite_with_feathered_mask
from src.models.sketch_generator import preprocess_sketch
from src.ui.app import _ModelManager
from src.utils.io_utils import (
    CheckpointManager,
    create_region_mask,
    create_synthetic_sketch,
    make_comparison_grid,
    resolve_artifact_path,
    resolve_project_paths,
    to_relative_posix,
)


def test_make_cutouts_shape_range_and_gradients() -> None:
    cutouts = MakeCutouts(cut_size=64, noise_fac=0.02, max_angle_deg=6.0)
    img = torch.rand(1, 3, 128, 128, requires_grad=True)
    out = cutouts(img, num_cutouts=5)
    assert out.shape == (5, 3, 64, 64)
    assert float(out.detach().min()) >= 0.0
    assert float(out.detach().max()) <= 1.0
    out.mean().backward()
    assert img.grad is not None
    assert torch.isfinite(img.grad).all()
    assert float(img.grad.abs().sum()) > 0.0


def test_make_cutouts_single_view() -> None:
    cutouts = MakeCutouts(cut_size=32, noise_fac=0.0)
    img = torch.rand(2, 3, 64, 64)
    out = cutouts(img, num_cutouts=1)
    assert out.shape == (2, 3, 32, 32)


def test_cosine_and_spherical_distance_analytical() -> None:
    u = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    ortho = F.normalize(torch.tensor([[0.0, 1.0, 0.0]]), dim=-1)
    opp = -u

    # Identical vectors
    assert cosine_distance_loss(u, u).item() == pytest.approx(0.0, abs=1e-6)
    assert spherical_distance_loss(u, u).item() == pytest.approx(0.0, abs=1e-6)

    # Orthogonal vectors: cosine dist = 1.0, spherical dist = 2 * (pi/4)^2
    assert cosine_distance_loss(u, ortho).item() == pytest.approx(1.0, abs=1e-6)
    expected_ortho = 2.0 * (math.pi / 4.0) ** 2
    assert spherical_distance_loss(u, ortho).item() == pytest.approx(expected_ortho, abs=1e-5)

    # Opposite vectors: cosine dist = 2.0, spherical dist clamped at chord=0.999999 for finite gradients
    assert cosine_distance_loss(u, opp).item() == pytest.approx(2.0, abs=1e-6)
    expected_opp = 2.0 * (math.asin(0.999999)) ** 2
    assert spherical_distance_loss(u, opp).item() == pytest.approx(expected_opp, abs=1e-3)


def test_spherical_distance_gradient_finite() -> None:
    u = torch.randn(4, 16, requires_grad=True)
    v = F.normalize(torch.randn(1, 16), dim=-1)
    loss = spherical_distance_loss(F.normalize(u, dim=-1), v)
    loss.backward()
    assert u.grad is not None
    assert torch.isfinite(u.grad).all()


def test_tv_loss_and_range_loss() -> None:
    flat = torch.full((1, 3, 16, 16), 0.5)
    assert total_variation_loss(flat).item() == pytest.approx(0.0, abs=1e-7)
    assert range_loss(flat).item() == pytest.approx(0.0, abs=1e-7)

    checker = torch.zeros(1, 3, 16, 16)
    checker[:, :, ::2, ::2] = 1.0
    assert total_variation_loss(checker).item() > 0.5

    oob = torch.tensor([[[[-0.5, 1.5]]]])
    # Both excursions have error 0.5 -> squared 0.25 -> mean 0.25
    assert range_loss(oob).item() == pytest.approx(0.25, abs=1e-6)


def test_composite_with_feathered_mask_hard_and_soft() -> None:
    orig = Image.new("RGB", (64, 64), (10, 20, 30))
    edited = Image.new("RGB", (64, 64), (240, 200, 100))
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[16:48, 16:48] = 1.0

    # Hard mask: exact preservation outside, exact replacement inside
    hard = np.asarray(composite_with_feathered_mask(orig, edited, mask, feather_radius=0))
    assert tuple(hard[0, 0]) == (10, 20, 30)
    assert tuple(hard[32, 32]) == (240, 200, 100)

    # Feathered mask: far background stays exact, center stays edited, border blends smoothly
    soft = np.asarray(composite_with_feathered_mask(orig, edited, mask, feather_radius=4))
    assert tuple(soft[0, 0]) == (10, 20, 30)
    assert soft[32, 32, 0] > 230
    border_r = int(soft[16, 32, 0])
    assert 10 < border_r < 240


def test_preprocess_sketch_polarity_inversion() -> None:
    # White canvas with dark stroke -> should invert to black bg with white stroke
    white_bg = Image.new("RGB", (64, 64), (255, 255, 255))
    white_arr = np.asarray(white_bg).copy()
    white_arr[30:34, 10:54] = 0
    inv = np.asarray(preprocess_sketch(Image.fromarray(white_arr), size=64))
    assert inv.shape == (64, 64, 3)
    assert inv[0, 0, 0] == 0
    assert inv[32, 32, 0] == 255

    # Black canvas with white stroke -> stays black bg with white stroke
    black_bg = np.zeros((64, 64, 3), dtype=np.uint8)
    black_bg[30:34, 10:54] = 255
    kept = np.asarray(preprocess_sketch(Image.fromarray(black_bg), size=64))
    assert kept[0, 0, 0] == 0
    assert kept[32, 32, 0] == 255


def test_prompt_optimizer_and_pil_helpers() -> None:
    enhanced = PromptOptimizer.enhance_prompt("a red apple", style="photorealistic")
    assert "a red apple" in enhanced and "85mm" in enhanced

    variants, weights = PromptOptimizer.build_prompt_ensemble("a cat on books")
    assert len(variants) == len(weights) == 4
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)

    diff = PromptOptimizer.compare_prompt_diff("a red apple", "a glossy red apple on marble")
    assert "+Added" in diff and "glossy" in diff

    sketches = [create_synthetic_sketch(k, size=128) for k in ("house", "cat", "mountain_sun", "sailboat")]
    mask = create_region_mask((128, 128), "center_box")
    assert mask.mode == "L" and mask.size == (128, 128)
    grid = make_comparison_grid(sketches, titles=["h", "c", "m", "s"], cols=2, cell_size=(64, 64))
    assert grid.size[0] > 128 and grid.size[1] > 128


def test_io_paths_env_override_and_checkpoint_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_root = tmp_path / "proj"
    custom_results = tmp_path / "out_results"
    monkeypatch.setenv("CLIP_T2I_ROOT", str(custom_root))
    monkeypatch.setenv("CLIP_T2I_RESULTS_DIR", str(custom_results))

    root, cfg, results_dir = resolve_project_paths(PROJECT_ROOT / "configs" / "default_config.yaml")
    assert root == custom_root.resolve()
    assert results_dir == custom_results.resolve()
    assert results_dir.is_dir()
    assert "models" in cfg

    rel = to_relative_posix(custom_root / "results" / "a.png", custom_root)
    assert rel == "results/a.png"
    assert resolve_artifact_path(rel, custom_root) == (custom_root / "results" / "a.png").resolve()

    ckpt_path = tmp_path / "metrics.json"
    ckpt = CheckpointManager(ckpt_path)
    ckpt.add_record("P01", {"clip_score": 71.5})
    assert ckpt.has_record("P01")
    reloaded = CheckpointManager(ckpt_path)
    assert reloaded.get_record("P01") == {"clip_score": 71.5}


def test_model_manager_lock_serializes_swaps() -> None:
    mgr = _ModelManager({})
    assert hasattr(mgr, "lock")
    active = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    def build_mock(tag: str):
        def _builder():
            nonlocal active, max_concurrent
            with counter_lock:
                active += 1
                max_concurrent = max(max_concurrent, active)
            time.sleep(0.03)
            with counter_lock:
                active -= 1
            return {"tag": tag}
        return _builder

    def worker(tag: str) -> None:
        with mgr.lock:
            mgr._swap_model(tag, build_mock(tag))

    threads = [threading.Thread(target=worker, args=(f"m{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_concurrent == 1


def test_aesthetic_weights_local_and_env_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local_file = tmp_path / "local_aes.pth"
    local_file.write_bytes(b"weights")
    resolved = IndependentEvaluator._resolve_aesthetic_weights(
        cache_dir=tmp_path / "cache",
        urls=[],
        local_path=local_file,
        hf_repo=None,
    )
    assert resolved == local_file

    env_file = tmp_path / "env_aes.pth"
    env_file.write_bytes(b"weights")
    monkeypatch.setenv("CLIP_T2I_AESTHETIC_WEIGHTS", str(env_file))
    resolved_env = IndependentEvaluator._resolve_aesthetic_weights(
        cache_dir=tmp_path / "cache",
        urls=[],
        local_path=None,
        hf_repo=None,
    )
    assert resolved_env == env_file

    monkeypatch.delenv("CLIP_T2I_AESTHETIC_WEIGHTS", raising=False)
    missing = IndependentEvaluator._resolve_aesthetic_weights(
        cache_dir=tmp_path / "empty_cache",
        urls=[],
        local_path=None,
        hf_repo=None,
    )
    assert missing is None


def test_pickscore_logits_math() -> None:
    from types import SimpleNamespace

    txt = torch.tensor([[1.0, 0.0, 0.0]])
    imgs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    scores, probs = compute_pickscore_logits(txt, imgs, logit_scale=10.0)
    assert scores.shape == (3,)
    assert probs.shape == (3,)
    assert scores[0].item() == pytest.approx(10.0, abs=1e-5)
    assert scores[1].item() == pytest.approx(0.0, abs=1e-5)
    assert scores[2].item() == pytest.approx(-10.0, abs=1e-5)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert probs[0].item() > probs[1].item() > probs[2].item()

    # Verify compatibility with transformers v5+ BaseModelOutputWithPooling wrappers
    wrapped_scores, wrapped_probs = compute_pickscore_logits(
        SimpleNamespace(pooler_output=txt),
        SimpleNamespace(pooler_output=imgs),
        logit_scale=10.0,
    )
    assert torch.allclose(wrapped_scores, scores)
    assert torch.allclose(wrapped_probs, probs)

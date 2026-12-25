"""Checkpoint-resumable experiment suite covering all ablations, 20-prompt benchmark, and bonuses."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.evaluator import IndependentEvaluator
from src.models.clip_guided_ddim import CLIPGuidedDDIMGenerator
from src.models.latent_diffusion import LatentDiffusionGenerator
from src.models.local_editor import LocalImageEditor
from src.models.sdxl_turbo import SDXLTurboGenerator
from src.models.sketch_generator import SketchToImageGenerator
from src.models.vqgan_clip import VQGANCLIPGenerator
from src.utils.io_utils import (
    CheckpointManager,
    create_region_mask,
    create_synthetic_sketch,
    ensure_dir,
    load_json,
    resolve_artifact_path,
    resolve_project_paths,
    to_relative_posix,
)
from src.utils.memory import flush_gpu, get_device


def _load_evaluator(cfg: Dict[str, Any], device: str, enable_pickscore: bool = False) -> IndependentEvaluator:
    ev_cfg = cfg["evaluator"]
    return IndependentEvaluator(
        clip_backbone=ev_cfg["clip_backbone"],
        clip_pretrained=ev_cfg["clip_pretrained"],
        aesthetic_weights_url=ev_cfg.get("aesthetic_weights_url"),
        aesthetic_weights_urls=ev_cfg.get("aesthetic_weights_urls"),
        aesthetic_weights_path=ev_cfg.get("aesthetic_weights_path"),
        aesthetic_weights_hf_repo=ev_cfg.get("aesthetic_weights_hf_repo"),
        aesthetic_weights_hf_filename=ev_cfg.get("aesthetic_weights_hf_filename", "sac+logos+ava1-l14-linearMSE.pth"),
        enable_pickscore=enable_pickscore or bool(ev_cfg.get("enable_pickscore", False)),
        pickscore_model=ev_cfg.get("pickscore_model", "yuvalkirstain/PickScore_v1"),
        pickscore_processor=ev_cfg.get("pickscore_processor", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
        device=device,
    )


def _evaluate_pending(
    ckpt: CheckpointManager,
    project_root: Path,
    cfg: Dict[str, Any],
    device: str,
) -> None:
    """Evaluate any saved images that do not yet have independent ViT-L/14 scores."""
    from PIL import Image

    all_records = ckpt.get_all()
    pending_keys = [k for k, v in all_records.items() if "clip_score" not in v and "unmasked_lpips" not in v]
    if not pending_keys:
        return

    evaluator = _load_evaluator(cfg, device)
    for key in pending_keys:
        rec = dict(all_records[key])
        img_path = resolve_artifact_path(rec["image_path"], project_root)
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        if rec.get("eval_kind") == "edit":
            orig_img = Image.open(resolve_artifact_path(rec["orig_image_path"], project_root)).convert("RGB")
            mask_img = Image.open(resolve_artifact_path(rec["mask_path"], project_root)).convert("L")
            metrics = evaluator.evaluate_edit(
                orig_img, img, mask_img, rec["base_prompt"], rec["edit_prompt"]
            )
        else:
            metrics = evaluator.evaluate_generation(img, rec["eval_prompt"])
        rec.update(metrics)
        ckpt.add_record(key, rec)
    evaluator.unload()


def run_loss_ablation(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "loss_ablation")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    clip_cfg = cfg["clip_guidance"]
    subset_ids = set(bench["ablation_subset_ids"])
    prompts = [p for p in bench["benchmark_prompts"] if p["id"] in subset_ids]

    loss_configs = [
        ("cosine", [(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])]),
        ("spherical", [(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])]),
        ("spherical_cutouts_tv", [(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])]),
        ("multi_clip", [tuple(x) for x in clip_cfg["ensemble_backbones"]]),
    ]

    for loss_type, backbones in loss_configs:
        pending = [p for p in prompts if not (resume and ckpt.has_record(f"{p['id']}_{loss_type}"))]
        if not pending:
            continue
        gen = VQGANCLIPGenerator(
            vqgan_primary=models_cfg["vqgan_primary"],
            vqgan_primary_subfolder=models_cfg["vqgan_primary_subfolder"],
            vqgan_primary_range=models_cfg["vqgan_primary_range"],
            vqgan_fallback=models_cfg["vqgan_fallback"],
            vqgan_fallback_subfolder=models_cfg["vqgan_fallback_subfolder"],
            vqgan_fallback_range=models_cfg["vqgan_fallback_range"],
            clip_backbones=backbones,
            device=device,
        )
        for p in pending:
            key = f"{p['id']}_{loss_type}"
            res = gen.generate(
                prompt=p["prompt"],
                size=cfg["generation_defaults"]["vqgan_clip"]["size"],
                steps=cfg["generation_defaults"]["vqgan_clip"]["steps"],
                lr=cfg["generation_defaults"]["vqgan_clip"]["lr"],
                loss_type=loss_type,
                num_cutouts=1 if loss_type in ("cosine", "spherical") else 16,
                seed=p["seed"],
                save_snapshots_every=50,
            )
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            for step_idx, snap in res.metadata.get("snapshots", []):
                snap.save(phase_dir / f"{key}_step{step_idx:03d}.png")
            ckpt.add_record(key, {
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "loss_type": loss_type,
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
                "loss_curve": [h["total_loss"] for h in res.history],
            })
        gen.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_prompt_ablation(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "prompt_ablation")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    subset_ids = set(bench["ablation_subset_ids"])
    prompts = [p for p in bench["benchmark_prompts"] if p["id"] in subset_ids]
    strategies = ["raw", "enhanced", "negative", "enhanced_negative"]

    pending_pairs = [
        (p, st) for p in prompts for st in strategies
        if not (resume and ckpt.has_record(f"{p['id']}_{st}"))
    ]
    if pending_pairs:
        ldm = LatentDiffusionGenerator(
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            device=device,
        )
        for p, st in pending_pairs:
            key = f"{p['id']}_{st}"
            res = ldm.generate(
                prompt=p["short_prompt"],
                size=512,
                steps=30,
                cfg_scale=7.5,
                prompt_strategy=st,
                seed=p["seed"],
            )
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "short_prompt": p["short_prompt"],
                "strategy": st,
                "effective_prompt": res.metadata["effective_prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        ldm.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_guidance_sweep(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "guidance_sweep")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    clip_cfg = cfg["clip_guidance"]
    prompts = bench["benchmark_prompts"][:4]

    cfg_scales = [1.0, 3.0, 7.5, 15.0, 25.0]
    pending_ldm = [
        (p, sc) for p in prompts for sc in cfg_scales
        if not (resume and ckpt.has_record(f"ldm_{p['id']}_cfg{sc}"))
    ]
    if pending_ldm:
        ldm = LatentDiffusionGenerator(
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            device=device,
        )
        for p, sc in pending_ldm:
            key = f"ldm_{p['id']}_cfg{sc}"
            res = ldm.generate(prompt=p["prompt"], size=512, steps=30, cfg_scale=sc, seed=p["seed"])
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "LatentDiffusion",
                "prompt_id": p["id"],
                "eval_prompt": p["prompt"],
                "scale": sc,
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        ldm.unload()

    clip_scales = [0.0, 4.0, 12.0, 28.0, 60.0]
    pending_ddim = [
        (p, sc) for p in prompts for sc in clip_scales
        if not (resume and ckpt.has_record(f"ddim_{p['id']}_clip{sc}"))
    ]
    if pending_ddim:
        ddim = CLIPGuidedDDIMGenerator(
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            clip_backbones=[(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])],
            device=device,
        )
        for p, sc in pending_ddim:
            key = f"ddim_{p['id']}_clip{sc}"
            res = ddim.generate(
                prompt=p["prompt"],
                size=384,
                steps=35,
                mode="hybrid",
                clip_guidance_scale=sc,
                cfg_scale=3.0,
                num_cutouts=8,
                seed=p["seed"],
            )
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "CLIPGuidedDDIM",
                "prompt_id": p["id"],
                "eval_prompt": p["prompt"],
                "scale": sc,
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        ddim.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_cross_model(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "cross_model")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    clip_cfg = cfg["clip_guidance"]
    all_prompts = bench["benchmark_prompts"]
    subset_ids = set(bench["ablation_subset_ids"])

    # 1. VQGAN + CLIP across all 20 prompts
    pending_vq = [p for p in all_prompts if not (resume and ckpt.has_record(f"vqgan_{p['id']}"))]
    if pending_vq:
        vq = VQGANCLIPGenerator(
            vqgan_primary=models_cfg["vqgan_primary"],
            vqgan_primary_subfolder=models_cfg["vqgan_primary_subfolder"],
            vqgan_primary_range=models_cfg["vqgan_primary_range"],
            vqgan_fallback=models_cfg["vqgan_fallback"],
            vqgan_fallback_subfolder=models_cfg["vqgan_fallback_subfolder"],
            vqgan_fallback_range=models_cfg["vqgan_fallback_range"],
            clip_backbones=[(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])],
            device=device,
        )
        for p in pending_vq:
            key = f"vqgan_{p['id']}"
            res = vq.generate(prompt=p["prompt"], size=256, steps=200, lr=0.15, loss_type="spherical_cutouts_tv", seed=p["seed"])
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "VQGAN+CLIP",
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        vq.unload()

    # 2. CLIP-Guided DDIM (hybrid across 20 prompts + pure_clip on 6-prompt subset)
    pending_hyb = [p for p in all_prompts if not (resume and ckpt.has_record(f"ddim_hybrid_{p['id']}"))]
    pending_pure = [p for p in all_prompts if p["id"] in subset_ids and not (resume and ckpt.has_record(f"ddim_pure_{p['id']}"))]
    if pending_hyb or pending_pure:
        ddim = CLIPGuidedDDIMGenerator(
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            clip_backbones=[(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])],
            device=device,
        )
        for p in pending_hyb:
            key = f"ddim_hybrid_{p['id']}"
            res = ddim.generate(prompt=p["prompt"], size=384, steps=40, mode="hybrid", clip_guidance_scale=12.0, cfg_scale=5.0, num_cutouts=8, seed=p["seed"])
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "CLIP-Guided DDIM (hybrid)",
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        for p in pending_pure:
            key = f"ddim_pure_{p['id']}"
            res = ddim.generate(
                prompt=p["prompt"],
                size=384,
                steps=40,
                mode="pure_clip",
                clip_guidance_scale=28.0,
                cfg_scale=0.0,
                num_cutouts=8,
                seed=p["seed"],
            )
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "CLIP-Guided DDIM (pure_clip)",
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        ddim.unload()

    # 3. Latent Diffusion (SD v1.5 + Prompt Opt) across all 20 prompts
    pending_ldm = [p for p in all_prompts if not (resume and ckpt.has_record(f"ldm_{p['id']}"))]
    if pending_ldm:
        ldm = LatentDiffusionGenerator(
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            device=device,
        )
        for p in pending_ldm:
            key = f"ldm_{p['id']}"
            res = ldm.generate(prompt=p["prompt"], size=512, steps=30, cfg_scale=7.5, prompt_strategy="enhanced_negative", seed=p["seed"])
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "Latent Diffusion (SD v1.5 + PromptOpt)",
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        ldm.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_cross_model_sdxl(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    """Optional P2 extension: benchmark SDXL-Turbo (ADD) on the same 20 prompts."""
    phase_dir = ensure_dir(results_dir / "cross_model")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    sdxl_cfg = cfg.get("generation_defaults", {}).get("sdxl_turbo", {})
    all_prompts = bench["benchmark_prompts"]

    pending = [p for p in all_prompts if not (resume and ckpt.has_record(f"sdxl_turbo_{p['id']}"))]
    if pending:
        gen = SDXLTurboGenerator(
            model_id=models_cfg.get("sdxl_turbo", "stabilityai/sdxl-turbo"),
            device=device,
        )
        for p in pending:
            key = f"sdxl_turbo_{p['id']}"
            res = gen.generate(
                prompt=p["prompt"],
                size=int(sdxl_cfg.get("size", 512)),
                steps=int(sdxl_cfg.get("steps", 4)),
                cfg_scale=float(sdxl_cfg.get("cfg_scale", 0.0)),
                prompt_strategy="raw",
                seed=p["seed"],
            )
            img_path = phase_dir / f"{key}.png"
            res.image.save(img_path)
            ckpt.add_record(key, {
                "model": "SDXL-Turbo (ADD)",
                "prompt_id": p["id"],
                "category": p["category"],
                "eval_prompt": p["prompt"],
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
                "image_path": to_relative_posix(img_path, project_root),
            })
        gen.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_eval_pickscore(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    """Optional P2 extension: attach PickScore human preference scores to cross_model images."""
    from PIL import Image

    from src.metrics.pickscore import PickScoreEvaluator

    _ = bench
    phase_dir = ensure_dir(results_dir / "cross_model")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    ev_cfg = cfg.get("evaluator", {})

    all_records = ckpt.get_all()
    pending_keys = [
        k for k, v in all_records.items()
        if not (resume and "pick_score" in v) and resolve_artifact_path(v["image_path"], project_root).exists()
    ]
    if not pending_keys:
        print("[eval_pickscore] No pending local images found under results/cross_model/.")
        return

    ps = PickScoreEvaluator(
        model_id=ev_cfg.get("pickscore_model", "yuvalkirstain/PickScore_v1"),
        processor_id=ev_cfg.get("pickscore_processor", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
        device=device,
    )
    for key in pending_keys:
        rec = dict(all_records[key])
        img = Image.open(resolve_artifact_path(rec["image_path"], project_root)).convert("RGB")
        rec["pick_score"] = ps.compute_score(img, rec["eval_prompt"])
        ckpt.add_record(key, rec)
    ps.unload()


def run_bonus_edit(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "bonus_edit")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    cases = bench["editing_cases"]

    pending_src = [c for c in cases if not (phase_dir / f"{c['id']}_orig.png").exists()]
    if pending_src:
        ldm = LatentDiffusionGenerator(models_cfg["sd_primary"], models_cfg["sd_fallback"], device=device)
        for c in pending_src:
            res = ldm.generate(prompt=c["base_prompt"], size=512, steps=30, cfg_scale=7.5, seed=c["seed"])
            res.image.save(phase_dir / f"{c['id']}_orig.png")
        ldm.unload()

    pending_edit = [c for c in cases if not (resume and ckpt.has_record(c["id"]))]
    if pending_edit:
        from PIL import Image

        editor = LocalImageEditor(models_cfg["sd_primary"], models_cfg["sd_fallback"], device=device)
        for c in pending_edit:
            orig_path = phase_dir / f"{c['id']}_orig.png"
            mask_path = phase_dir / f"{c['id']}_mask.png"
            edit_path = phase_dir / f"{c['id']}_edited.png"

            mask_img = create_region_mask((512, 512), c["mask_region"])
            mask_img.save(mask_path)
            orig_img = Image.open(orig_path).convert("RGB")
            res = editor.edit(orig_img, mask_img, c["edit_prompt"], size=512, steps=35, strength=0.95, cfg_scale=9.0, seed=c["seed"])
            res.image.save(edit_path)

            ckpt.add_record(c["id"], {
                "case_id": c["id"],
                "eval_kind": "edit",
                "base_prompt": c["base_prompt"],
                "edit_prompt": c["edit_prompt"],
                "mask_region": c["mask_region"],
                "orig_image_path": to_relative_posix(orig_path, project_root),
                "mask_path": to_relative_posix(mask_path, project_root),
                "image_path": to_relative_posix(edit_path, project_root),
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
            })
        editor.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def run_bonus_sketch(
    cfg: Dict[str, Any], bench: Dict[str, Any], project_root: Path, results_dir: Path, resume: bool
) -> None:
    phase_dir = ensure_dir(results_dir / "bonus_sketch")
    ckpt = CheckpointManager(phase_dir / "metrics.json")
    device = get_device()
    models_cfg = cfg["models"]
    cases = bench["sketch_cases"]
    scales = [0.5, 0.9, 1.3]

    pending = [
        (c, sc) for c in cases for sc in scales
        if not (resume and ckpt.has_record(f"{c['id']}_ctrl{sc}"))
    ]
    if pending:
        sgen = SketchToImageGenerator(
            controlnet_id=models_cfg["controlnet_scribble"],
            sd_primary=models_cfg["sd_primary"],
            sd_fallback=models_cfg["sd_fallback"],
            device=device,
        )
        for c, sc in pending:
            key = f"{c['id']}_ctrl{sc}"
            sketch = create_synthetic_sketch(c["sketch_type"], size=512)
            sketch_path = phase_dir / f"{c['id']}_sketch.png"
            if not sketch_path.exists():
                sketch.save(sketch_path)

            res = sgen.generate(prompt=c["prompt"], sketch_image=sketch, size=512, steps=30, control_scale=sc, seed=c["seed"])
            out_path = phase_dir / f"{key}.png"
            res.image.save(out_path)
            ckpt.add_record(key, {
                "case_id": c["id"],
                "sketch_type": c["sketch_type"],
                "control_scale": sc,
                "eval_prompt": c["prompt"],
                "image_path": to_relative_posix(out_path, project_root),
                "sketch_path": to_relative_posix(sketch_path, project_root),
                "latency_sec": res.latency_sec,
                "peak_vram_gb": res.peak_vram_gb,
            })
        sgen.unload()

    _evaluate_pending(ckpt, project_root, cfg, device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CLIP-T2I experiments with resumable JSON checkpointing")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--benchmarks", default="benchmarks/prompts_20.json")
    parser.add_argument(
        "--phase",
        choices=[
            "loss_ablation",
            "prompt_ablation",
            "guidance_sweep",
            "cross_model",
            "cross_model_sdxl",
            "eval_pickscore",
            "bonus_edit",
            "bonus_sketch",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--resume", action="store_true", help="Skip records already checkpointed")
    parser.add_argument("--auto-unassign", action="store_true", help="Disconnect Colab GPU runtime after completion")
    args = parser.parse_args()

    project_root, cfg, results_dir = resolve_project_paths(args.config)
    bench = load_json(project_root / args.benchmarks)

    core_runners = {
        "loss_ablation": run_loss_ablation,
        "prompt_ablation": run_prompt_ablation,
        "guidance_sweep": run_guidance_sweep,
        "cross_model": run_cross_model,
        "bonus_edit": run_bonus_edit,
        "bonus_sketch": run_bonus_sketch,
    }
    all_runners = {
        **core_runners,
        "cross_model_sdxl": run_cross_model_sdxl,
        "eval_pickscore": run_eval_pickscore,
    }
    selected = list(core_runners.keys()) if args.phase == "all" else [args.phase]
    for phase_name in selected:
        print(f"=== Running phase: {phase_name} (resume={args.resume}) ===")
        all_runners[phase_name](cfg, bench, project_root, results_dir, args.resume)
        flush_gpu()

    if args.auto_unassign:
        try:
            from google.colab import runtime

            print("Auto-unassigning Colab runtime to conserve compute units...")
            runtime.unassign()
        except Exception as err:
            print(f"Skipped Colab runtime unassign ({err}).")


if __name__ == "__main__":
    main()

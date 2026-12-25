"""Fast end-to-end smoke test (~5 min on Colab T4) verifying all 3 models, 2 bonuses, and metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.evaluator import IndependentEvaluator
from src.models.clip_guided_ddim import CLIPGuidedDDIMGenerator
from src.models.latent_diffusion import LatentDiffusionGenerator
from src.models.local_editor import LocalImageEditor
from src.models.sketch_generator import SketchToImageGenerator
from src.models.vqgan_clip import VQGANCLIPGenerator
from src.utils.io_utils import (
    create_region_mask,
    create_synthetic_sketch,
    ensure_dir,
    make_comparison_grid,
    resolve_project_paths,
    save_json,
)
from src.utils.memory import flush_gpu, get_device


def run_smoke_test(config_path: str = "configs/default_config.yaml") -> None:
    _, cfg, results_dir = resolve_project_paths(config_path)
    out_dir = ensure_dir(results_dir / "smoke_test")
    device = get_device()
    models_cfg = cfg["models"]
    clip_cfg = cfg["clip_guidance"]

    prompt = "a red vintage sports car parked beside a sunlit ocean cliff, detailed photography"
    edit_prompt = "a dramatic glowing green aurora borealis and starry night sky above dark ocean cliffs, detailed photography"
    sketch_prompt = "a cozy Scandinavian timber cabin in a snowy pine forest at golden hour"

    summary = {"device": device, "runs": []}
    grid_images = []
    grid_titles = []

    print(f"[SmokeTest] Running on device={device}, saving to {out_dir}")

    # 1. Model A: VQGAN + CLIP (60 steps)
    vqgan = VQGANCLIPGenerator(
        vqgan_primary=models_cfg["vqgan_primary"],
        vqgan_primary_subfolder=models_cfg["vqgan_primary_subfolder"],
        vqgan_primary_range=models_cfg["vqgan_primary_range"],
        vqgan_fallback=models_cfg["vqgan_fallback"],
        vqgan_fallback_subfolder=models_cfg["vqgan_fallback_subfolder"],
        vqgan_fallback_range=models_cfg["vqgan_fallback_range"],
        clip_backbones=[(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])],
        device=device,
    )
    res_vq = vqgan.generate(prompt=prompt, size=256, steps=100, lr=0.15, num_cutouts=8, seed=42)
    res_vq.image.save(out_dir / "01_vqgan_clip.png")
    vqgan.unload()

    # 2. Model B: CLIP-Guided DDIM (pure + hybrid, 30 steps)
    ddim = CLIPGuidedDDIMGenerator(
        sd_primary=models_cfg["sd_primary"],
        sd_fallback=models_cfg["sd_fallback"],
        clip_backbones=[(clip_cfg["primary_backbone"], clip_cfg["primary_pretrained"])],
        device=device,
    )
    res_pure = ddim.generate(prompt=prompt, size=384, steps=30, mode="pure_clip", clip_guidance_scale=28.0, num_cutouts=6, seed=42)
    res_pure.image.save(out_dir / "02_ddim_pure_clip.png")

    res_hyb = ddim.generate(prompt=prompt, size=384, steps=30, mode="hybrid", clip_guidance_scale=12.0, cfg_scale=5.0, num_cutouts=6, seed=42)
    res_hyb.image.save(out_dir / "03_ddim_hybrid.png")
    ddim.unload()

    # 3. Model C: Latent Diffusion (20 steps)
    ldm = LatentDiffusionGenerator(
        sd_primary=models_cfg["sd_primary"],
        sd_fallback=models_cfg["sd_fallback"],
        device=device,
    )
    res_ldm = ldm.generate(prompt=prompt, size=512, steps=20, cfg_scale=7.5, prompt_strategy="enhanced_negative", seed=42)
    res_ldm.image.save(out_dir / "04_latent_diffusion.png")
    ldm.unload()

    # 4. Bonus I: Local Masked Image Editor
    edit_mask = create_region_mask((512, 512), "top_half")
    edit_mask.save(out_dir / "05a_edit_mask.png")
    editor = LocalImageEditor(
        sd_primary=models_cfg["sd_primary"],
        sd_fallback=models_cfg["sd_fallback"],
        device=device,
    )
    res_edit = editor.edit(
        source_image=res_ldm.image,
        mask_image=edit_mask,
        edit_prompt=edit_prompt,
        size=512,
        steps=30,
        strength=0.95,
        cfg_scale=9.0,
        seed=42,
    )
    res_edit.image.save(out_dir / "05b_local_edited.png")
    editor.unload()

    # 5. Bonus II: Text + Sketch via ControlNet-Scribble
    sketch_img = create_synthetic_sketch("house", size=512)
    sketch_img.save(out_dir / "06a_synthetic_sketch.png")
    sketch_gen = SketchToImageGenerator(
        controlnet_id=models_cfg["controlnet_scribble"],
        sd_primary=models_cfg["sd_primary"],
        sd_fallback=models_cfg["sd_fallback"],
        device=device,
    )
    res_sketch = sketch_gen.generate(prompt=sketch_prompt, sketch_image=sketch_img, size=512, steps=20, control_scale=0.9, seed=42)
    res_sketch.image.save(out_dir / "06b_sketch_generated.png")
    sketch_gen.unload()

    # 6. Independent ViT-L/14 + Aesthetic + LPIPS evaluation
    ev_cfg = cfg["evaluator"]
    evaluator = IndependentEvaluator(
        clip_backbone=ev_cfg["clip_backbone"],
        clip_pretrained=ev_cfg["clip_pretrained"],
        aesthetic_weights_url=ev_cfg.get("aesthetic_weights_url"),
        aesthetic_weights_urls=ev_cfg.get("aesthetic_weights_urls"),
        aesthetic_weights_path=ev_cfg.get("aesthetic_weights_path"),
        aesthetic_weights_hf_repo=ev_cfg.get("aesthetic_weights_hf_repo"),
        aesthetic_weights_hf_filename=ev_cfg.get("aesthetic_weights_hf_filename", "sac+logos+ava1-l14-linearMSE.pth"),
        enable_pickscore=bool(ev_cfg.get("enable_pickscore", False)),
        pickscore_model=ev_cfg.get("pickscore_model", "yuvalkirstain/PickScore_v1"),
        pickscore_processor=ev_cfg.get("pickscore_processor", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
        device=device,
    )

    for res in (res_vq, res_pure, res_hyb, res_ldm):
        metrics = evaluator.evaluate_generation(res.image, prompt)
        summary["runs"].append({
            "model": res.model_name,
            "latency_sec": res.latency_sec,
            "peak_vram_gb": res.peak_vram_gb,
            **metrics,
        })
        grid_images.append(res.image)
        grid_titles.append(f"{res.model_name} | CLIP {metrics['clip_score']:.1f}")

    edit_metrics = evaluator.evaluate_edit(res_ldm.image, res_edit.image, edit_mask, prompt, edit_prompt)
    summary["runs"].append({
        "model": res_edit.model_name,
        "latency_sec": res_edit.latency_sec,
        "peak_vram_gb": res_edit.peak_vram_gb,
        **edit_metrics,
    })
    grid_images.append(res_edit.image)
    grid_titles.append(f"Edited | LPIPS {edit_metrics['unmasked_lpips']:.3f}")

    sketch_metrics = evaluator.evaluate_generation(res_sketch.image, sketch_prompt)
    summary["runs"].append({
        "model": res_sketch.model_name,
        "latency_sec": res_sketch.latency_sec,
        "peak_vram_gb": res_sketch.peak_vram_gb,
        **sketch_metrics,
    })
    grid_images.append(res_sketch.image)
    grid_titles.append(f"Text+Sketch | CLIP {sketch_metrics['clip_score']:.1f}")

    evaluator.unload()
    flush_gpu()

    grid = make_comparison_grid(grid_images, titles=grid_titles, cols=3)
    grid.save(out_dir / "smoke_summary_grid.png")
    save_json(summary, out_dir / "smoke_summary.json")
    print("[SmokeTest] Completed successfully! Summary saved to:", out_dir / "smoke_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast Phase 1 end-to-end smoke test")
    parser.add_argument("--config", default="configs/default_config.yaml")
    args = parser.parse_args()
    run_smoke_test(args.config)


if __name__ == "__main__":
    main()

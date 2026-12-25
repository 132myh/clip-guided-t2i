"""Single-image CLI entry point for CLIP-guided text-to-image generation & editing.

Examples:
    python infer.py --model ldm --prompt "a misty alpine lake at sunrise" --out outputs/lake.png
    python infer.py --model ddim --prompt "starry lighthouse oil painting" --ddim-mode hybrid --out outputs/ddim.png
    python infer.py --model vqgan --prompt "cyberpunk neon alley" --loss spherical_cutouts_tv --out outputs/vqgan.png
    python infer.py --model sdxl_turbo --prompt "a golden retriever in autumn leaves" --out outputs/turbo.png
    python infer.py --model edit --image assets/examples/cottage_orig.png \\
        --mask assets/examples/cottage_mask.png --prompt "aurora borealis night sky" --out outputs/edit.png
    python infer.py --model sketch --sketch assets/examples/sketch_cabin.png \\
        --prompt "cozy timber cabin in a snowy pine forest" --out outputs/sketch.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from src.utils.io_utils import ensure_dir, resolve_project_paths
from src.utils.memory import flush_gpu, get_device


def _build_evaluator(cfg: Dict[str, Any], device: str, enable_pickscore: bool = False) -> Any:
    from src.metrics.evaluator import IndependentEvaluator

    ev_cfg = cfg.get("evaluator", {})
    return IndependentEvaluator(
        clip_backbone=ev_cfg.get("clip_backbone", "ViT-L-14"),
        clip_pretrained=ev_cfg.get("clip_pretrained", "openai"),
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate or edit a single image with CLIP-guided & diffusion backends.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=["vqgan", "ddim", "ldm", "sdxl_turbo", "edit", "sketch"],
        default="ldm",
        help="Generative or editing backend to run.",
    )
    parser.add_argument("--prompt", required=True, help="Text prompt (or target edit description for --model edit).")
    parser.add_argument("--out", default="outputs/out.png", help="Output image file path.")
    parser.add_argument("--config", default="configs/default_config.yaml", help="YAML configuration path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--size", type=int, default=None, help="Square output resolution (uses model default if unset).")
    parser.add_argument("--steps", type=int, default=None, help="Sampling or optimization steps.")
    parser.add_argument("--cfg-scale", type=float, default=None, help="Classifier-Free Guidance scale.")
    parser.add_argument("--clip-scale", type=float, default=None, help="CLIP gradient scale (ddim only).")
    parser.add_argument("--ddim-mode", choices=["hybrid", "pure_clip"], default="hybrid", help="DDIM guidance mode.")
    parser.add_argument(
        "--loss",
        choices=["cosine", "spherical", "spherical_cutouts_tv", "multi_clip"],
        default="spherical_cutouts_tv",
        help="CLIP loss strategy for vqgan / ddim.",
    )
    parser.add_argument(
        "--strategy",
        choices=["raw", "enhanced", "negative", "enhanced_negative"],
        default="enhanced_negative",
        help="Prompt strategy for ldm / sdxl_turbo.",
    )
    parser.add_argument(
        "--style",
        choices=["balanced", "photorealistic", "artistic", "cinematic", "minimal"],
        default="balanced",
        help="Prompt expansion style preset.",
    )
    parser.add_argument("--rerank-n", type=int, default=1, help="Best-of-N CLIP reranking candidates (ldm only).")
    parser.add_argument("--image", default=None, help="Source image path (required for --model edit).")
    parser.add_argument("--mask", default=None, help="White-on-black mask image path (required for --model edit).")
    parser.add_argument("--strength", type=float, default=0.95, help="Inpainting edit strength (edit only).")
    parser.add_argument("--feather", type=int, default=8, help="Gaussian mask feather radius in pixels (edit only).")
    parser.add_argument("--sketch", default=None, help="Input sketch image path (required for --model sketch).")
    parser.add_argument("--control-scale", type=float, default=0.9, help="ControlNet conditioning scale (sketch only).")
    parser.add_argument("--evaluate", action="store_true", help="Score output with independent ViT-L/14 + Aesthetic.")
    parser.add_argument("--pickscore", action="store_true", help="Also compute human preference PickScore.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    _, cfg, _ = resolve_project_paths(args.config)
    models_cfg = cfg.get("models", {})
    clip_cfg = cfg.get("clip_guidance", {})
    gen_defaults = cfg.get("generation_defaults", {})
    device = get_device()

    out_path = Path(args.out)
    ensure_dir(out_path.parent)

    multi_clip = args.loss == "multi_clip"
    backbones = (
        [tuple(x) for x in clip_cfg.get("ensemble_backbones", [["ViT-B-32", "openai"], ["ViT-B-16", "openai"]])]
        if multi_clip
        else [(clip_cfg.get("primary_backbone", "ViT-B-32"), clip_cfg.get("primary_pretrained", "openai"))]
    )

    orig_img = None
    mask_img = None

    if args.model == "vqgan":
        from src.models.vqgan_clip import VQGANCLIPGenerator

        d = gen_defaults.get("vqgan_clip", {})
        gen = VQGANCLIPGenerator(
            vqgan_primary=models_cfg.get("vqgan_primary", "amused/amused-256"),
            vqgan_primary_subfolder=models_cfg.get("vqgan_primary_subfolder", "vqvae"),
            vqgan_primary_range=models_cfg.get("vqgan_primary_range", "zero_to_one"),
            vqgan_fallback=models_cfg.get("vqgan_fallback", "CompVis/ldm-text2im-large-256"),
            vqgan_fallback_subfolder=models_cfg.get("vqgan_fallback_subfolder", "vqvae"),
            vqgan_fallback_range=models_cfg.get("vqgan_fallback_range", "minus_one_to_one"),
            clip_backbones=backbones,
            device=device,
        )
        res = gen.generate(
            prompt=args.prompt,
            size=args.size or int(d.get("size", 256)),
            steps=args.steps or int(d.get("steps", 200)),
            lr=float(d.get("lr", 0.15)),
            loss_type=args.loss,
            num_cutouts=int(d.get("num_cutouts", 16)),
            seed=args.seed,
        )
        gen.unload()
    elif args.model == "ddim":
        from src.models.clip_guided_ddim import CLIPGuidedDDIMGenerator

        d = gen_defaults.get("clip_guided_ddim", {})
        default_clip = d.get("clip_guidance_scale_pure", 28.0) if args.ddim_mode == "pure_clip" else d.get(
            "clip_guidance_scale", 12.0
        )
        default_cfg = d.get("cfg_scale_pure", 0.0) if args.ddim_mode == "pure_clip" else d.get("cfg_scale_hybrid", 5.0)
        gen = CLIPGuidedDDIMGenerator(
            sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
            sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
            clip_backbones=backbones,
            device=device,
        )
        res = gen.generate(
            prompt=args.prompt,
            size=args.size or int(d.get("size", 384)),
            steps=args.steps or int(d.get("steps", 40)),
            mode=args.ddim_mode,
            clip_guidance_scale=args.clip_scale if args.clip_scale is not None else float(default_clip),
            cfg_scale=args.cfg_scale if args.cfg_scale is not None else float(default_cfg),
            loss_type=args.loss,
            num_cutouts=int(d.get("num_cutouts", 8)),
            seed=args.seed,
        )
        gen.unload()
    elif args.model == "ldm":
        from src.models.latent_diffusion import LatentDiffusionGenerator

        d = gen_defaults.get("latent_diffusion", {})
        gen = LatentDiffusionGenerator(
            sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
            sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
            device=device,
        )
        res = gen.generate(
            prompt=args.prompt,
            size=args.size or int(d.get("size", 512)),
            steps=args.steps or int(d.get("steps", 30)),
            cfg_scale=args.cfg_scale if args.cfg_scale is not None else float(d.get("cfg_scale", 7.5)),
            prompt_strategy=args.strategy,
            style=args.style,
            rerank_n=args.rerank_n,
            seed=args.seed,
        )
        gen.unload()
    elif args.model == "sdxl_turbo":
        from src.models.sdxl_turbo import SDXLTurboGenerator

        d = gen_defaults.get("sdxl_turbo", {})
        gen = SDXLTurboGenerator(
            model_id=models_cfg.get("sdxl_turbo", "stabilityai/sdxl-turbo"),
            device=device,
        )
        res = gen.generate(
            prompt=args.prompt,
            size=args.size or int(d.get("size", 512)),
            steps=args.steps or int(d.get("steps", 4)),
            cfg_scale=args.cfg_scale if args.cfg_scale is not None else float(d.get("cfg_scale", 0.0)),
            prompt_strategy=args.strategy if args.strategy != "enhanced_negative" else "raw",
            style=args.style,
            seed=args.seed,
        )
        gen.unload()
    elif args.model == "edit":
        from PIL import Image

        from src.models.local_editor import LocalImageEditor

        if not args.image or not args.mask:
            parser.error("--model edit requires both --image and --mask.")
        d = gen_defaults.get("local_editor", {})
        orig_img = Image.open(args.image).convert("RGB")
        mask_img = Image.open(args.mask).convert("L")
        editor = LocalImageEditor(
            sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
            sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
            device=device,
        )
        res = editor.edit(
            source_image=orig_img,
            mask_image=mask_img,
            edit_prompt=args.prompt,
            size=args.size or int(d.get("size", 512)),
            steps=args.steps or int(d.get("steps", 35)),
            strength=args.strength,
            cfg_scale=args.cfg_scale if args.cfg_scale is not None else float(d.get("cfg_scale", 9.0)),
            feather_radius=args.feather,
            seed=args.seed,
        )
        editor.unload()
    else:
        from PIL import Image

        from src.models.sketch_generator import SketchToImageGenerator

        if not args.sketch:
            parser.error("--model sketch requires --sketch.")
        d = gen_defaults.get("sketch_generator", {})
        sketch_img = Image.open(args.sketch).convert("RGB")
        gen = SketchToImageGenerator(
            controlnet_id=models_cfg.get("controlnet_scribble", "lllyasviel/sd-controlnet-scribble"),
            sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
            sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
            device=device,
        )
        res = gen.generate(
            prompt=args.prompt,
            sketch_image=sketch_img,
            size=args.size or int(d.get("size", 512)),
            steps=args.steps or int(d.get("steps", 30)),
            cfg_scale=args.cfg_scale if args.cfg_scale is not None else float(d.get("cfg_scale", 7.5)),
            control_scale=args.control_scale,
            seed=args.seed,
        )
        gen.unload()

    res.image.save(out_path)
    print(f"[clip-t2i] Model: {res.model_name}")
    print(f"[clip-t2i] Saved: {out_path}")
    print(f"[clip-t2i] Latency: {res.latency_sec:.2f}s | Peak VRAM: {res.peak_vram_gb:.2f} GB | Device: {device}")

    if args.evaluate or args.pickscore:
        evaluator = _build_evaluator(cfg, device=device, enable_pickscore=args.pickscore)
        if args.model == "edit" and orig_img is not None and mask_img is not None:
            metrics = evaluator.evaluate_edit(orig_img, res.image, mask_img, args.prompt, args.prompt)
            print(
                f"[clip-t2i] Metrics: CLIP gain {metrics['clip_score_gain']:+.2f} | "
                f"Unmasked LPIPS {metrics['unmasked_lpips']:.4f} | Aesthetic {metrics['aesthetic_score']:.2f}"
            )
        else:
            metrics = evaluator.evaluate_generation(res.image, args.prompt)
            msg = (
                f"[clip-t2i] Metrics: CLIPScore (ViT-L/14) {metrics['clip_score']:.2f} | "
                f"Aesthetic {metrics['aesthetic_score']:.2f}"
            )
            if "pick_score" in metrics:
                msg += f" | PickScore {metrics['pick_score']:.4f}"
            print(msg)
        evaluator.unload()
    flush_gpu()


if __name__ == "__main__":
    main()

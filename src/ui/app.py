"""4-Tab Interactive Gradio Application for CLIP-Guided Text-to-Image Generation."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.guidance.prompt_optimizer import PromptOptimizer
from src.metrics.evaluator import IndependentEvaluator
from src.models.clip_guided_ddim import CLIPGuidedDDIMGenerator
from src.models.latent_diffusion import LatentDiffusionGenerator
from src.models.local_editor import LocalImageEditor
from src.models.sdxl_turbo import SDXLTurboGenerator
from src.models.sketch_generator import SketchToImageGenerator
from src.models.vqgan_clip import VQGANCLIPGenerator
from src.utils.io_utils import make_comparison_grid, resolve_project_paths
from src.utils.memory import flush_gpu, get_device

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "assets" / "examples"


class _ModelManager:
    """Thread-safe manager keeping at most one heavy backend + one evaluator on GPU."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.lock = threading.Lock()
        self._active_key: Optional[str] = None
        self._active_model: Any = None
        self._evaluator: Optional[IndependentEvaluator] = None

    def get_evaluator(self) -> IndependentEvaluator:
        if self._evaluator is None:
            ev_cfg = self.cfg.get("evaluator", {})
            self._evaluator = IndependentEvaluator(
                clip_backbone=ev_cfg.get("clip_backbone", "ViT-L-14"),
                clip_pretrained=ev_cfg.get("clip_pretrained", "openai"),
                aesthetic_weights_url=ev_cfg.get("aesthetic_weights_url"),
                aesthetic_weights_urls=ev_cfg.get("aesthetic_weights_urls"),
                aesthetic_weights_path=ev_cfg.get("aesthetic_weights_path"),
                aesthetic_weights_hf_repo=ev_cfg.get("aesthetic_weights_hf_repo"),
                aesthetic_weights_hf_filename=ev_cfg.get(
                    "aesthetic_weights_hf_filename", "sac+logos+ava1-l14-linearMSE.pth"
                ),
                enable_pickscore=bool(ev_cfg.get("enable_pickscore", False)),
                pickscore_model=ev_cfg.get("pickscore_model", "yuvalkirstain/PickScore_v1"),
                pickscore_processor=ev_cfg.get("pickscore_processor", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
                device=self.device,
            )
        return self._evaluator

    def _swap_model(self, key: str, builder: Any) -> Any:
        if self._active_key == key and self._active_model is not None:
            return self._active_model
        if self._active_model is not None:
            if hasattr(self._active_model, "unload"):
                self._active_model.unload()
            self._active_model = None
            self._active_key = None
            flush_gpu()
        self._active_model = builder()
        self._active_key = key
        return self._active_model

    def get_generator(self, name: str, multi_clip: bool = False) -> Any:
        models_cfg = self.cfg.get("models", {})
        clip_cfg = self.cfg.get("clip_guidance", {})
        backbones = (
            [tuple(x) for x in clip_cfg.get("ensemble_backbones", [["ViT-B-32", "openai"], ["ViT-B-16", "openai"]])]
            if multi_clip
            else [(clip_cfg.get("primary_backbone", "ViT-B-32"), clip_cfg.get("primary_pretrained", "openai"))]
        )

        if name == "VQGAN+CLIP":
            key = f"vqgan_{'multi' if multi_clip else 'single'}"
            return self._swap_model(
                key,
                lambda: VQGANCLIPGenerator(
                    vqgan_primary=models_cfg.get("vqgan_primary", "amused/amused-256"),
                    vqgan_primary_subfolder=models_cfg.get("vqgan_primary_subfolder", "vqvae"),
                    vqgan_primary_range=models_cfg.get("vqgan_primary_range", "zero_to_one"),
                    vqgan_fallback=models_cfg.get("vqgan_fallback", "CompVis/ldm-text2im-large-256"),
                    vqgan_fallback_subfolder=models_cfg.get("vqgan_fallback_subfolder", "vqvae"),
                    vqgan_fallback_range=models_cfg.get("vqgan_fallback_range", "minus_one_to_one"),
                    clip_backbones=backbones,
                    device=self.device,
                ),
            )
        if name == "CLIP-Guided DDIM":
            key = f"ddim_{'multi' if multi_clip else 'single'}"
            return self._swap_model(
                key,
                lambda: CLIPGuidedDDIMGenerator(
                    sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
                    sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
                    clip_backbones=backbones,
                    device=self.device,
                ),
            )
        if name == "Latent Diffusion":
            return self._swap_model(
                "ldm",
                lambda: LatentDiffusionGenerator(
                    sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
                    sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
                    device=self.device,
                ),
            )
        if name == "SDXL-Turbo (Fast)":
            return self._swap_model(
                "sdxl_turbo",
                lambda: SDXLTurboGenerator(
                    model_id=models_cfg.get("sdxl_turbo", "stabilityai/sdxl-turbo"),
                    device=self.device,
                ),
            )
        if name == "LocalEditor":
            return self._swap_model(
                "editor",
                lambda: LocalImageEditor(
                    sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
                    sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
                    device=self.device,
                ),
            )
        if name == "SketchGenerator":
            return self._swap_model(
                "sketch",
                lambda: SketchToImageGenerator(
                    controlnet_id=models_cfg.get("controlnet_scribble", "lllyasviel/sd-controlnet-scribble"),
                    sd_primary=models_cfg.get("sd_primary", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
                    sd_fallback=models_cfg.get("sd_fallback", "sd-legacy/stable-diffusion-v1-5"),
                    device=self.device,
                ),
            )
        raise ValueError(f"Unknown backend: {name}")


def _run_single_generation(
    manager: _ModelManager,
    model_name: str,
    prompt: str,
    loss_type: str,
    guidance_scale: float,
    steps: int,
    seed: int,
    prompt_strategy: str = "raw",
) -> Any:
    multi_clip = loss_type == "multi_clip"
    gen = manager.get_generator(model_name, multi_clip=multi_clip)

    if model_name == "VQGAN+CLIP":
        return gen.generate(prompt=prompt, steps=steps, loss_type=loss_type, seed=seed)
    if model_name == "CLIP-Guided DDIM":
        return gen.generate(
            prompt=prompt,
            steps=steps,
            mode="hybrid",
            clip_guidance_scale=guidance_scale * 2.0,
            cfg_scale=5.0,
            loss_type=loss_type,
            seed=seed,
        )
    if model_name == "SDXL-Turbo (Fast)":
        return gen.generate(
            prompt=prompt,
            steps=max(1, min(int(steps), 4)),
            cfg_scale=0.0,
            prompt_strategy="raw",
            seed=seed,
        )
    return gen.generate(
        prompt=prompt,
        steps=steps,
        cfg_scale=guidance_scale,
        prompt_strategy=prompt_strategy,
        seed=seed,
    )


def _extract_editor_image_and_mask(
    editor_val: Any, fallback_img: Any, fallback_mask: Any
) -> Tuple[Any, Any]:
    """Extract (source_image, binary_L_mask) defensively across Gradio ImageEditor versions."""
    from PIL import Image

    if isinstance(editor_val, dict):
        bg = editor_val.get("background")
        layers = editor_val.get("layers") or []
        if bg is not None and layers:
            bg_rgb = bg.convert("RGB")
            mask_acc = np.zeros((bg_rgb.height, bg_rgb.width), dtype=np.float32)
            for layer in layers:
                if layer is None:
                    continue
                rgba = layer.convert("RGBA").resize(bg_rgb.size, Image.Resampling.NEAREST)
                alpha = np.asarray(rgba, dtype=np.float32)[..., 3]
                mask_acc = np.maximum(mask_acc, (alpha > 10.0).astype(np.float32))
            if mask_acc.sum() > 0:
                return bg_rgb, Image.fromarray((mask_acc * 255).astype(np.uint8), mode="L")
        if bg is not None and fallback_mask is not None:
            return bg.convert("RGB"), fallback_mask.convert("L")

    if fallback_img is not None and fallback_mask is not None:
        return fallback_img.convert("RGB"), fallback_mask.convert("L")

    raise ValueError("Please provide a source image and paint a mask (or upload both image & mask).")


def _extract_sketch_image(sketch_val: Any, fallback_sketch: Any) -> Any:
    """Extract a PIL sketch image cleanly from Gradio Sketchpad/ImageEditor or upload."""
    if sketch_val is not None:
        if isinstance(sketch_val, dict):
            comp = sketch_val.get("composite") or sketch_val.get("background")
            if comp is not None:
                return comp
        else:
            return sketch_val
    if fallback_sketch is not None:
        return fallback_sketch
    raise ValueError("Please draw a sketch on the canvas or upload a sketch image.")


def _example_path(filename: str) -> Optional[str]:
    p = EXAMPLES_DIR / filename
    return str(p) if p.is_file() else None


def build_demo(config_path: str = "configs/default_config.yaml") -> Any:
    """Construct the thread-safe 4-Tab Gradio Blocks interface."""
    import gradio as gr

    _, cfg, _ = resolve_project_paths(config_path)
    manager = _ModelManager(cfg)

    def on_enhance_prompt(raw_text: str, style: str) -> str:
        return PromptOptimizer.enhance_prompt(raw_text, style=style)

    def on_compare_prompts(
        prompt_a: str,
        prompt_b: str,
        model_name: str,
        loss_type: str,
        guidance_scale: float,
        steps: int,
        seed: int,
    ) -> Tuple[Any, Any, str]:
        if not prompt_a.strip() or not prompt_b.strip():
            raise gr.Error("Both Version A and Version B prompts must be non-empty.")

        with manager.lock:
            res_a = _run_single_generation(
                manager, model_name, prompt_a, loss_type, guidance_scale, int(steps), int(seed), prompt_strategy="raw"
            )
            res_b = _run_single_generation(
                manager,
                model_name,
                prompt_b,
                loss_type,
                guidance_scale,
                int(steps),
                int(seed),
                prompt_strategy="negative",
            )
            evaluator = manager.get_evaluator()
            ev_a = evaluator.evaluate_generation(res_a.image, prompt_a)
            ev_b = evaluator.evaluate_generation(res_b.image, prompt_b)

        diff_summary = PromptOptimizer.compare_prompt_diff(prompt_a, prompt_b)
        delta_clip = round(ev_b["clip_score"] - ev_a["clip_score"], 3)
        delta_aes = round(ev_b["aesthetic_score"] - ev_a["aesthetic_score"], 3)

        report_md = f"""### Quantitative Prompt Adjustment Comparison ({model_name})
**Prompt Diff:** `{diff_summary}`

| Metric | Version A (Baseline) | Version B (Adjusted) | Delta (B - A) |
| :--- | :---: | :---: | :---: |
| **CLIPScore (ViT-L/14)** | {ev_a['clip_score']:.2f} | {ev_b['clip_score']:.2f} | {delta_clip:+.2f} |
| **LAION Aesthetic (1–10)** | {ev_a['aesthetic_score']:.2f} | {ev_b['aesthetic_score']:.2f} | {delta_aes:+.2f} |
| **Latency (s)** | {res_a.latency_sec:.2f}s | {res_b.latency_sec:.2f}s | {res_b.latency_sec - res_a.latency_sec:+.2f}s |
| **Peak VRAM (GB)** | {res_a.peak_vram_gb:.2f} GB | {res_b.peak_vram_gb:.2f} GB | — |
"""
        return res_a.image, res_b.image, report_md

    def on_arena_run(
        prompt: str,
        arena_mode: str,
        seed: int,
    ) -> Tuple[Any, List[List[Any]]]:
        if not prompt.strip():
            raise gr.Error("Prompt cannot be empty.")

        images: List[Any] = []
        titles: List[str] = []
        rows: List[List[Any]] = []

        with manager.lock:
            evaluator = manager.get_evaluator()
            if arena_mode == "Compare 3 Generative Models":
                configs = [
                    ("VQGAN+CLIP", "spherical_cutouts_tv", 7.5, 160),
                    ("CLIP-Guided DDIM", "spherical_cutouts_tv", 7.5, 35),
                    ("Latent Diffusion", "spherical", 7.5, 30),
                ]
                for m_name, l_type, g_scale, st in configs:
                    res = _run_single_generation(
                        manager, m_name, prompt, l_type, g_scale, st, int(seed), prompt_strategy="enhanced_negative"
                    )
                    ev = evaluator.evaluate_generation(res.image, prompt)
                    images.append(res.image)
                    titles.append(f"{m_name} | CLIP {ev['clip_score']:.1f}")
                    rows.append([m_name, l_type, ev["clip_score"], ev["aesthetic_score"], res.latency_sec,
                                 res.peak_vram_gb])
            else:
                losses = ["cosine", "spherical", "spherical_cutouts_tv", "multi_clip"]
                for l_type in losses:
                    res = _run_single_generation(
                        manager, "VQGAN+CLIP", prompt, l_type, 7.5, 160, int(seed)
                    )
                    ev = evaluator.evaluate_generation(res.image, prompt)
                    images.append(res.image)
                    titles.append(f"{l_type} | CLIP {ev['clip_score']:.1f}")
                    rows.append(["VQGAN+CLIP", l_type, ev["clip_score"], ev["aesthetic_score"], res.latency_sec,
                                 res.peak_vram_gb])

        grid = make_comparison_grid(images, titles=titles, cols=min(3, len(images)))
        return grid, rows

    def on_local_edit(
        editor_val: Any,
        fallback_img: Any,
        fallback_mask: Any,
        orig_prompt: str,
        edit_prompt: str,
        strength: float,
        feather_radius: int,
        seed: int,
    ) -> Tuple[Any, Any, str]:
        try:
            src_img, mask_img = _extract_editor_image_and_mask(editor_val, fallback_img, fallback_mask)
        except ValueError as err:
            raise gr.Error(str(err)) from err

        if not edit_prompt.strip():
            raise gr.Error("Please enter a target edit description.")

        with manager.lock:
            editor = manager.get_generator("LocalEditor")
            res = editor.edit(
                source_image=src_img,
                mask_image=mask_img,
                edit_prompt=edit_prompt,
                strength=float(strength),
                feather_radius=int(feather_radius),
                seed=int(seed),
            )
            evaluator = manager.get_evaluator()
            ev = evaluator.evaluate_edit(
                orig_img=src_img,
                edited_img=res.image,
                mask_img=mask_img,
                orig_prompt=orig_prompt or edit_prompt,
                edit_prompt=edit_prompt,
            )

        metrics_md = (
            f"**CLIPScore (Target Edit):** {ev['orig_clip_to_edit_prompt']:.2f} → "
            f"**{ev['edited_clip_to_edit_prompt']:.2f}** (`{ev['clip_score_gain']:+.2f}`)  \n"
            f"**Unmasked Background LPIPS (lower = better):** `{ev['unmasked_lpips']:.4f}`  \n"
            f"**Aesthetic Score:** `{ev['aesthetic_score']:.2f}` | **Latency:** `{res.latency_sec:.2f}s`"
        )
        return mask_img, res.image, metrics_md

    def on_sketch_generate(
        sketch_val: Any,
        fallback_sketch: Any,
        prompt: str,
        control_scale: float,
        cfg_scale: float,
        seed: int,
    ) -> Tuple[Any, Any, str]:
        try:
            raw_sketch = _extract_sketch_image(sketch_val, fallback_sketch)
        except ValueError as err:
            raise gr.Error(str(err)) from err

        if not prompt.strip():
            raise gr.Error("Please enter a text prompt describing the sketch.")

        with manager.lock:
            gen = manager.get_generator("SketchGenerator")
            res = gen.generate(
                prompt=prompt,
                sketch_image=raw_sketch,
                control_scale=float(control_scale),
                cfg_scale=float(cfg_scale),
                seed=int(seed),
            )
            ev = manager.get_evaluator().evaluate_generation(res.image, prompt)

        metrics_md = (
            f"**CLIPScore (ViT-L/14):** `{ev['clip_score']:.2f}` | "
            f"**LAION Aesthetic:** `{ev['aesthetic_score']:.2f}` | "
            f"**Latency:** `{res.latency_sec:.2f}s` | **Control Scale:** `{control_scale}`"
        )
        return res.metadata["preprocessed_sketch"], res.image, metrics_md

    with gr.Blocks(title="CLIP-Guided Text-to-Image Generation System") as demo:
        gr.Markdown(
            "# CLIP-Guided Text-to-Image Generation System\n"
            "Multi-paradigm generation (`VQGAN+CLIP`, `CLIP-Guided DDIM`, `Latent Diffusion`, `SDXL-Turbo`), "
            "independent `ViT-L/14` evaluation, local masked editing, and multimodal text+sketch synthesis."
        )

        with gr.Tab("1. Prompt Comparison Lab"):
            with gr.Row():
                prompt_a_in = gr.Textbox(
                    label="Version A: Initial Prompt",
                    value="a vintage lighthouse on coastal cliffs",
                    lines=2,
                )
                prompt_b_in = gr.Textbox(
                    label="Version B: Adjusted / Refined Prompt",
                    value=(
                        "a solitary stone lighthouse perched on dramatic ocean cliffs "
                        "under a swirling starry night sky, oil painting"
                    ),
                    lines=2,
                )
            with gr.Row():
                style_dd = gr.Dropdown(
                    ["balanced", "photorealistic", "artistic", "cinematic", "minimal"],
                    value="artistic",
                    label="Auto-Enhancer Style",
                )
                enhance_btn = gr.Button("Auto-Enhance Version A → Version B")
            with gr.Row():
                model_dd = gr.Dropdown(
                    ["Latent Diffusion", "SDXL-Turbo (Fast)", "CLIP-Guided DDIM", "VQGAN+CLIP"],
                    value="Latent Diffusion",
                    label="Generative Backend",
                )
                loss_dd = gr.Dropdown(
                    ["spherical_cutouts_tv", "spherical", "cosine", "multi_clip"],
                    value="spherical_cutouts_tv",
                    label="CLIP Loss Strategy (for VQGAN / DDIM)",
                )
                gscale_sl = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="Guidance Scale")
                steps_sl = gr.Slider(1, 250, value=30, step=1, label="Optimization / Sampling Steps")
                seed_num = gr.Number(value=42, precision=0, label="Seed")
            compare_btn = gr.Button("Generate & Compare Side-by-Side", variant="primary")
            with gr.Row():
                out_a = gr.Image(label="Version A Output", type="pil")
                out_b = gr.Image(label="Version B Output", type="pil")
            compare_md = gr.Markdown()

            gr.Examples(
                examples=[
                    [
                        "a vintage lighthouse on coastal cliffs",
                        "a vintage lighthouse on coastal cliffs, expressive fine art illustration, masterful brushwork",
                        "Latent Diffusion",
                        "spherical_cutouts_tv",
                        7.5,
                        30,
                        42,
                    ],
                    [
                        "a golden retriever in autumn leaves",
                        "a happy golden retriever sitting in crisp autumn maple leaves at golden hour, 85mm photography",
                        "SDXL-Turbo (Fast)",
                        "spherical_cutouts_tv",
                        1.0,
                        4,
                        101,
                    ],
                    [
                        "a steaming coffee cup near a rainy window",
                        "a steaming ceramic cup of latte art on an oak table next to a rainy window, tungsten bokeh",
                        "CLIP-Guided DDIM",
                        "spherical_cutouts_tv",
                        6.0,
                        35,
                        103,
                    ],
                ],
                inputs=[prompt_a_in, prompt_b_in, model_dd, loss_dd, gscale_sl, steps_sl, seed_num],
                label="Quick Prompt Comparison Presets",
            )

            enhance_btn.click(on_enhance_prompt, inputs=[prompt_a_in, style_dd], outputs=[prompt_b_in])
            compare_btn.click(
                on_compare_prompts,
                inputs=[prompt_a_in, prompt_b_in, model_dd, loss_dd, gscale_sl, steps_sl, seed_num],
                outputs=[out_a, out_b, compare_md],
            )

        with gr.Tab("2. Model & Loss Strategy Arena"):
            arena_prompt = gr.Textbox(
                label="Shared Benchmark Prompt",
                value="a neon-drenched cyberpunk alleyway in midnight rain with glowing signs",
            )
            with gr.Row():
                arena_mode = gr.Radio(
                    ["Compare 3 Generative Models", "Compare 4 CLIP Loss Strategies (VQGAN+CLIP)"],
                    value="Compare 3 Generative Models",
                    label="Comparison Mode",
                )
                arena_seed = gr.Number(value=42, precision=0, label="Seed")
            arena_btn = gr.Button("Run Arena Benchmark", variant="primary")
            arena_grid = gr.Image(label="Side-by-Side Comparison Grid", type="pil")
            arena_table = gr.Dataframe(
                headers=["Model", "Loss", "CLIPScore", "Aesthetic", "Latency (s)", "VRAM (GB)"],
                datatype=["str", "str", "number", "number", "number", "number"],
                label="Independent Evaluation Metrics (ViT-L/14)",
            )
            gr.Examples(
                examples=[
                    [
                        "a neon-drenched cyberpunk alleyway in midnight rain with glowing signs",
                        "Compare 3 Generative Models",
                        42,
                    ],
                    [
                        "a solitary stone lighthouse perched on ocean cliffs under a starry night sky, oil painting",
                        "Compare 3 Generative Models",
                        201,
                    ],
                    [
                        "ethereal floating sky islands with waterfalls cascading into pink clouds at twilight",
                        "Compare 4 CLIP Loss Strategies (VQGAN+CLIP)",
                        401,
                    ],
                ],
                inputs=[arena_prompt, arena_mode, arena_seed],
                label="Benchmark Presets",
            )
            arena_btn.click(on_arena_run, inputs=[arena_prompt, arena_mode, arena_seed], outputs=[arena_grid, arena_table])

        with gr.Tab("3. Local Masked Image Editor"):
            gr.Markdown("Upload or draw a mask over the region you want to modify while keeping the rest intact.")
            with gr.Row():
                editor_canvas = gr.ImageEditor(label="Source Image + Brush Mask Canvas", type="pil")
                with gr.Column():
                    fb_img = gr.Image(label="Optional Fallback Source Image", type="pil")
                    fb_mask = gr.Image(label="Optional Fallback White-on-Black Mask", type="pil")
            with gr.Row():
                edit_orig_prompt = gr.Textbox(
                    label="Original Context Description (optional)",
                    value="a wooden cottage in a green meadow under a clear blue daytime sky",
                )
                edit_target_prompt = gr.Textbox(
                    label="Target Edit Description (for masked region)",
                    value="a dramatic starry aurora borealis night sky glowing above a quiet landscape",
                )
            with gr.Row():
                edit_strength = gr.Slider(0.3, 1.0, value=0.95, step=0.05, label="Edit Strength")
                edit_feather = gr.Slider(0, 20, value=8, step=1, label="Boundary Feather Radius (px)")
                edit_seed = gr.Number(value=42, precision=0, label="Seed")
            edit_btn = gr.Button("Apply Blended Local Edit", variant="primary")
            with gr.Row():
                edit_mask_preview = gr.Image(label="Extracted Binary Mask", type="pil")
                edit_out_img = gr.Image(label="Locally Edited Result", type="pil")
            edit_md = gr.Markdown()

            edit_examples = []
            cottage_img, cottage_mask = _example_path("cottage_orig.png"), _example_path("cottage_mask.png")
            if cottage_img and cottage_mask:
                edit_examples.append([
                    cottage_img,
                    cottage_mask,
                    "a wooden cottage in a green meadow under a clear blue daytime sky",
                    "a dramatic starry aurora borealis night sky glowing above a quiet landscape, detailed photography",
                    0.95,
                    8,
                    42,
                ])
            cat_img, cat_mask = _example_path("cat_orig.png"), _example_path("cat_mask.png")
            if cat_img and cat_mask:
                edit_examples.append([
                    cat_img,
                    cat_mask,
                    "a fluffy white cat sitting on a minimalist beige sofa in a sunlit living room",
                    "a small golden corgi puppy sitting on a minimalist beige sofa in a sunlit living room",
                    0.95,
                    8,
                    42,
                ])
            if edit_examples:
                gr.Examples(
                    examples=edit_examples,
                    inputs=[
                        fb_img,
                        fb_mask,
                        edit_orig_prompt,
                        edit_target_prompt,
                        edit_strength,
                        edit_feather,
                        edit_seed,
                    ],
                    label="Local Edit Presets (loads into fallback image + mask slots)",
                )

            edit_btn.click(
                on_local_edit,
                inputs=[
                    editor_canvas,
                    fb_img,
                    fb_mask,
                    edit_orig_prompt,
                    edit_target_prompt,
                    edit_strength,
                    edit_feather,
                    edit_seed,
                ],
                outputs=[edit_mask_preview, edit_out_img, edit_md],
            )

        with gr.Tab("4. Text + Sketch Multimodal Studio"):
            gr.Markdown("Sketch a rough layout and combine it with a natural-language prompt via ControlNet-Scribble.")
            with gr.Row():
                sketch_canvas = gr.Sketchpad(label="Draw Freehand Sketch", type="pil")
                sketch_upload = gr.Image(label="Or Upload Sketch Image", type="pil")
            sketch_prompt = gr.Textbox(
                label="Text Description",
                value="a cozy Scandinavian timber cabin in a snowy pine forest at golden hour",
            )
            with gr.Row():
                sketch_ctrl = gr.Slider(0.2, 1.6, value=0.9, step=0.1, label="Sketch Control Scale")
                sketch_cfg = gr.Slider(2.0, 15.0, value=7.5, step=0.5, label="CFG Scale")
                sketch_seed = gr.Number(value=42, precision=0, label="Seed")
            sketch_btn = gr.Button("Generate from Text + Sketch", variant="primary")
            with gr.Row():
                sketch_proc_out = gr.Image(label="Preprocessed Scribble Map", type="pil")
                sketch_gen_out = gr.Image(label="Multimodal Generated Image", type="pil")
            sketch_md = gr.Markdown()

            sketch_examples = []
            cabin_sk = _example_path("sketch_cabin.png")
            if cabin_sk:
                sketch_examples.append([
                    cabin_sk,
                    "a cozy Scandinavian timber cabin in a snowy pine forest at golden hour",
                    0.9,
                    7.5,
                    42,
                ])
            mtn_sk = _example_path("sketch_mountain.png")
            if mtn_sk:
                sketch_examples.append([
                    mtn_sk,
                    "dramatic alpine peaks reflecting in a calm mountain lake at sunrise",
                    0.9,
                    7.5,
                    42,
                ])
            if sketch_examples:
                gr.Examples(
                    examples=sketch_examples,
                    inputs=[sketch_upload, sketch_prompt, sketch_ctrl, sketch_cfg, sketch_seed],
                    label="Sketch Conditioning Presets",
                )

            sketch_btn.click(
                on_sketch_generate,
                inputs=[sketch_canvas, sketch_upload, sketch_prompt, sketch_ctrl, sketch_cfg, sketch_seed],
                outputs=[sketch_proc_out, sketch_gen_out, sketch_md],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch CLIP-Guided T2I Gradio UI")
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share URL")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.config)
    demo.queue(default_concurrency_limit=1)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

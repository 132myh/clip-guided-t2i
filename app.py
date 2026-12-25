"""Hugging Face Spaces & local launcher entry point for the 4-tab Gradio demo."""

from __future__ import annotations

from src.ui.app import build_demo

demo = build_demo("configs/default_config.yaml")
demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

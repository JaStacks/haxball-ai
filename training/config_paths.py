"""Resolve config paths for local dev and Modal (/root layout)."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return repo root locally (.../haxball-ai) or /root on Modal."""
    here = Path(__file__).resolve().parent
    # Local: training/config_paths.py -> ../configs
    if (here.parent / "configs").is_dir():
        return here.parent
    # Modal: /root/train_modal.py or /root/training/*.py -> /root/configs
    if (here / "configs").is_dir():
        return here
    modal_root = Path("/root")
    if (modal_root / "configs").is_dir():
        return modal_root
    return here.parent


def config_path(name: str) -> Path:
    return project_root() / "configs" / name

"""Checkpoint read/write for local and Modal volume paths."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = ROOT / "checkpoints"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def meta_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "meta.json"


def model_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "model.pt"


def write_meta(checkpoint_dir: Path, meta: dict) -> None:
    ensure_dir(checkpoint_dir)
    meta_path(checkpoint_dir).write_text(json.dumps(meta, indent=2))


def read_meta(checkpoint_dir: Path) -> dict:
    p = meta_path(checkpoint_dir)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def save_checkpoint(
    checkpoint_dir: Path,
    state_dict,
    meta: dict,
    *,
    also_latest: Path | None = None,
) -> Path:
    """Save model.pt + meta.json under checkpoint_dir."""
    ensure_dir(checkpoint_dir)
    import torch

    out = model_path(checkpoint_dir)
    torch.save(state_dict, out)
    write_meta(checkpoint_dir, meta)
    if also_latest is not None:
        ensure_dir(also_latest)
        shutil.copy2(out, model_path(also_latest))
        write_meta(also_latest, meta)
    return out


def load_state_dict(checkpoint_dir: Path):
    import torch

    p = model_path(checkpoint_dir)
    if not p.exists():
        raise FileNotFoundError(f"No checkpoint at {p}")
    return torch.load(p, map_location="cpu", weights_only=True)


def run_dir(base: Path, prefix: str = "run") -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return ensure_dir(base / f"{prefix}_{ts}")


def list_snapshots(snapshot_dir: Path, limit: int = 20) -> list[Path]:
    if not snapshot_dir.exists():
        return []
    dirs = sorted(snapshot_dir.glob("*/model.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.parent for p in dirs[:limit]]

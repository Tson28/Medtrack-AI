"""Tái lập: cố định seed, ghi cấu hình + git hash vào thư mục kết quả của mỗi lần chạy."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from medtrack.config import AppConfig

_TRACKED_PACKAGES = (
    "numpy",
    "pydantic",
    "pyyaml",
    "typer",
    "torch",
    "scikit-learn",
    "lightgbm",
    "ultralytics",
    "mediapipe",
)


def seed_everything(seed: int) -> None:
    """Cố định seed cho random, numpy và (nếu đã cài) torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip()


def get_git_info(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Trả về {"hash": str|None, "dirty": bool|None}; None nếu không phải kho git."""
    cwd = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[2]
    head = _git(["rev-parse", "HEAD"], cwd)
    if not head:
        return {"hash": None, "dirty": None}
    status = _git(["status", "--porcelain"], cwd)
    return {"hash": head, "dirty": None if status is None else bool(status)}


def _package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def snapshot_run(
    cfg: AppConfig,
    out_dir: str | Path,
    command: str | None = None,
    repo_dir: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Ghi config_resolved.yaml và run_info.json (git hash, phiên bản gói, seed) vào out_dir.

    Returns:
        Đường dẫn run_info.json.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config_resolved.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False, allow_unicode=True)
    info: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "git": get_git_info(repo_dir),
        "seed": cfg.project.seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "command": command if command is not None else " ".join(sys.argv),
    }
    if extra:
        info["extra"] = extra
    path = out / "run_info.json"
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

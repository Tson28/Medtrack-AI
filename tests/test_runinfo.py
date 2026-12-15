import json
import random
import subprocess
from pathlib import Path

import numpy as np
import yaml

from medtrack.config import AppConfig, load_config
from medtrack.runinfo import get_git_info, seed_everything, snapshot_run


def test_seed_everything_is_deterministic():
    seed_everything(123)
    a = (random.random(), np.random.rand())
    seed_everything(123)
    b = (random.random(), np.random.rand())
    assert a == b


def _git_repo(path: Path) -> None:
    run = lambda *a: subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-qm", "x")


def test_git_info_and_snapshot(tmp_path: Path, cfg: AppConfig):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_repo(repo)
    info = get_git_info(repo)
    assert info["hash"] and len(info["hash"]) == 40 and info["dirty"] is False
    (repo / "new.txt").write_text("x")
    assert get_git_info(repo)["dirty"] is True

    out = tmp_path / "run"
    path = snapshot_run(cfg, out, command="test", repo_dir=repo)
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["git"]["hash"] == info["hash"]
    assert meta["seed"] == cfg.project.seed
    assert meta["command"] == "test"
    saved = yaml.safe_load((out / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert AppConfig.model_validate(saved) == cfg  # cấu hình đã ghi nạp lại được y hệt


def test_git_info_outside_repo_is_none(tmp_path: Path):
    assert get_git_info(tmp_path) == {"hash": None, "dirty": None}


def test_default_config_roundtrip(cfg):
    assert load_config() == cfg

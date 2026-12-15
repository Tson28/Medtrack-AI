"""Fixture dùng chung: cấu hình và một bộ dữ liệu tổng hợp 10 người."""

import shutil
from pathlib import Path

import pytest

from medtrack.config import AppConfig, load_config
from medtrack.data.splits import build_splits, write_splits
from medtrack.data.synthetic import generate_dataset


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return load_config()


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory, cfg: AppConfig) -> Path:
    """Bộ dữ liệu chỉ đọc: 10 subject x S1-S8, đã chia tập."""
    root = tmp_path_factory.mktemp("synthetic")
    records = generate_dataset(cfg, root, n_subjects=10, seed=0)
    write_splits(root / cfg.data.splits_file, build_splits(cfg.data, records, 0))
    return root


@pytest.fixture()
def mutable_root(synthetic_root: Path, tmp_path: Path) -> Path:
    """Bản sao có thể sửa của bộ dữ liệu."""
    dst = tmp_path / "data"
    shutil.copytree(synthetic_root, dst)
    return dst


@pytest.fixture(scope="session")
def mini_raw(tmp_path_factory: pytest.TempPathFactory, cfg: AppConfig):
    """Dataset mini GIẢ (ảnh + XML CVAT), chỉ đọc: (thư mục ảnh, đường dẫn XML)."""
    pytest.importorskip("cv2")
    from medtrack.data.mini_detection import make_mini_dataset

    img, xml, _ = make_mini_dataset(tmp_path_factory.mktemp("mini_raw"), cfg)
    return img, xml


@pytest.fixture()
def mini_ds(tmp_path: Path, cfg: AppConfig, mini_raw) -> Path:
    """Dataset YOLO đã chuyển từ dataset mini (bản riêng cho mỗi test, ghi được)."""
    from medtrack.data.cvat_to_yolo import convert_cvat_to_yolo

    img, xml = mini_raw
    out = tmp_path / "ds"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    assert res.ok, res.errors
    return out

"""Nạp bộ dữ liệu đã có nhãn theo tập (train/val/test/hard_test) cho huấn luyện GĐ 4.

Bố cục (giống bộ sinh tổng hợp và ``medtrack validate``): ``clips/<session_id>.npz``,
``annotations.csv``, ``sessions.json``, ``splits.json``. Nhãn khung lấy từ ``labels`` trong .npz nếu
có; nếu không (clip trích từ video) thì dựng từ annotations.csv.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.annotations import (
    ClipArrays,
    SessionRecord,
    group_by_clip,
    load_clip_npz,
    read_segments_csv,
    read_sessions_json,
    segments_to_frame_labels,
)
from medtrack.data.splits import SPLIT_NAMES, read_splits


@dataclass(frozen=True)
class LabeledClip:
    """Một phiên: đặc trưng khung, nhãn khung, nhãn phiên."""

    record: SessionRecord
    clip: ClipArrays
    labels: np.ndarray  # (T,) chỉ số hành động

    @property
    def session_id(self) -> str:
        return self.record.session_id

    @property
    def subject_id(self) -> str:
        return self.record.subject_id


def is_synthetic(root: str | Path) -> bool:
    """True nếu thư mục là dữ liệu tổng hợp (có synthetic_meta.json với cờ synthetic)."""
    meta = Path(root) / "synthetic_meta.json"
    if not meta.is_file():
        return False
    try:
        return bool(json.loads(meta.read_text(encoding="utf-8")).get("synthetic", False))
    except (OSError, ValueError):
        return False


def load_split_clips(root: str | Path, cfg: AppConfig) -> dict[str, list[LabeledClip]]:
    """Nạp mọi phiên và gom theo tập của subject (theo splits.json; ném lỗi nếu rò rỉ).

    Phiên của subject không có trong splits.json bị bỏ qua (không bao giờ ngầm đưa vào train).
    """
    root = Path(root)
    split = read_splits(root / cfg.data.splits_file)
    split.assert_disjoint()
    subj_to_split = split.subject_to_split()
    records = read_sessions_json(root / cfg.data.sessions_file)
    seg_path = root / cfg.data.annotations_file
    segs = group_by_clip(read_segments_csv(seg_path)) if seg_path.is_file() else {}

    out: dict[str, list[LabeledClip]] = {name: [] for name in SPLIT_NAMES}
    for rec in records:
        name = subj_to_split.get(rec.subject_id)
        if name is None:
            continue
        clip = load_clip_npz(root / cfg.data.clip_dir / f"{rec.session_id}.npz")
        if clip.labels is not None:
            labels = clip.labels.astype(np.int64)
        elif rec.session_id in segs:
            labels = segments_to_frame_labels(segs[rec.session_id], clip.n_frames, clip.fps)
            labels = labels.astype(np.int64)
        else:
            raise ValueError(f"{rec.session_id}: không có nhãn khung (.npz hay annotations.csv)")
        out[name].append(LabeledClip(record=rec, clip=clip, labels=labels))
    return out

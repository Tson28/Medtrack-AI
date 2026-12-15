"""Đọc/ghi annotations.csv (nhãn đoạn) và sessions.json (nhãn phiên); chuyển đổi nhãn theo khung.

annotations.csv: clip_id, subject_id, start_sec, end_sec, label
sessions.json  : danh sách bản ghi SessionRecord. Giả định: một phiên = một clip và
                 ``clip_id == session_id`` (xem docs/ASSUMPTIONS.md).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from medtrack.features.spec import NUM_FEATURES, NUM_MASKS
from medtrack.schemas import ACTION_INDEX, Action, DifficultyFlag, Outcome

CSV_COLUMNS: tuple[str, ...] = ("clip_id", "subject_id", "start_sec", "end_sec", "label")


class Segment(BaseModel):
    """Một đoạn có nhãn hành động trong clip."""

    model_config = ConfigDict(extra="forbid")

    clip_id: str = Field(min_length=1)
    subject_id: str = Field(min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float
    label: Action

    @model_validator(mode="after")
    def _check(self) -> Segment:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec phải lớn hơn start_sec")
        return self


class SessionRecord(BaseModel):
    """Nhãn cấp phiên (một bản ghi trong sessions.json)."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    subject_id: str = Field(min_length=1)
    outcome: Outcome
    difficulty_flags: list[DifficultyFlag] = Field(default_factory=list)
    num_sips: int = Field(ge=0)
    time_to_complete_sec: float | None = Field(default=None, ge=0.0)
    verified_by_mouth_check: bool
    pill_type: str
    lighting: str
    camera_angle: str
    # Phụ kiện che mặt/miệng (ví dụ "mask", "glasses"); tùy chọn, dùng cho đánh giá độ bền.
    accessories: list[str] = Field(default_factory=list)
    scenario: str | None = None  # chỉ có ở dữ liệu tổng hợp

    @field_validator("difficulty_flags")
    @classmethod
    def _unique(cls, v: list[DifficultyFlag]) -> list[DifficultyFlag]:
        if len(set(v)) != len(v):
            raise ValueError("difficulty_flags không được trùng")
        return v


@dataclass(frozen=True)
class ClipArrays:
    """Nội dung một clip đặc trưng (.npz): features (T, F), masks (T, 4), labels (T,)."""

    features: np.ndarray
    masks: np.ndarray
    labels: np.ndarray | None  # None với clip trích xuất từ video (nhãn nằm trong annotations.csv)
    fps: float

    @property
    def n_frames(self) -> int:
        """Số khung."""
        return int(self.features.shape[0])

    @property
    def duration_sec(self) -> float:
        """Độ dài (giây)."""
        return self.n_frames / self.fps


# --------------------------------------------------------------------------- segments


def read_segments_csv(path: str | Path) -> list[Segment]:
    """Đọc annotations.csv; ném ValueError kèm số dòng nếu có dòng sai."""
    segments, errors = read_segments_lenient(path)
    if errors:
        raise ValueError("annotations.csv có lỗi:\n" + "\n".join(errors))
    return segments


def read_segments_lenient(path: str | Path) -> tuple[list[Segment], list[str]]:
    """Đọc annotations.csv, gom lỗi theo dòng thay vì dừng ở lỗi đầu tiên."""
    segments: list[Segment] = []
    errors: list[str] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or set(reader.fieldnames) != set(CSV_COLUMNS):
            got = None if reader.fieldnames is None else list(reader.fieldnames)
            return [], [f"Cột sai: cần {list(CSV_COLUMNS)}, nhận {got}"]
        for line_no, row in enumerate(reader, start=2):
            try:
                segments.append(Segment.model_validate(row))
            except ValidationError as exc:
                err = exc.errors()[0]
                loc = ".".join(str(p) for p in err["loc"])
                errors.append(f"dòng {line_no}: {loc or 'bản ghi'}: {err['msg']}")
    return segments, errors


def write_segments_csv(path: str | Path, segments: Iterable[Segment]) -> None:
    """Ghi annotations.csv."""
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for s in segments:
            writer.writerow(
                [s.clip_id, s.subject_id, f"{s.start_sec:.6f}", f"{s.end_sec:.6f}", s.label.value]
            )


def group_by_clip(segments: Iterable[Segment]) -> dict[str, list[Segment]]:
    """Gom đoạn theo clip, sắp theo thời gian bắt đầu."""
    groups: dict[str, list[Segment]] = defaultdict(list)
    for s in segments:
        groups[s.clip_id].append(s)
    return {k: sorted(v, key=lambda s: s.start_sec) for k, v in groups.items()}


def segments_to_frame_labels(
    segments: Iterable[Segment],
    n_frames: int,
    fps: float,
    background: Action = Action.IDLE,
) -> np.ndarray:
    """Chuyển các đoạn thành nhãn theo khung (int8). Khung không được gán nhận ``background``.

    Nếu các đoạn chồng lấn, đoạn xuất hiện sau thắng (validate.py báo chồng lấn là lỗi).
    """
    labels = np.full(n_frames, ACTION_INDEX[background], dtype=np.int8)
    for s in segments:
        a = max(0, round(s.start_sec * fps))
        b = min(n_frames, round(s.end_sec * fps))
        if b > a:
            labels[a:b] = ACTION_INDEX[s.label]
    return labels


def frame_labels_to_segments(
    labels: np.ndarray, fps: float, clip_id: str, subject_id: str
) -> list[Segment]:
    """Mã hóa chạy-dài nhãn theo khung thành các đoạn liền kề."""
    action_list = list(Action)
    n = len(labels)
    segments: list[Segment] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[start]:
            segments.append(
                Segment(
                    clip_id=clip_id,
                    subject_id=subject_id,
                    start_sec=round(start / fps, 6),
                    end_sec=round(i / fps, 6),
                    label=action_list[int(labels[start])],
                )
            )
            start = i
    return segments


# --------------------------------------------------------------------------- sessions


def read_sessions_json(path: str | Path) -> list[SessionRecord]:
    """Đọc sessions.json (danh sách bản ghi)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("sessions.json phải là một danh sách bản ghi")
    return [SessionRecord.model_validate(item) for item in data]


def write_sessions_json(path: str | Path, sessions: Iterable[SessionRecord]) -> None:
    """Ghi sessions.json."""
    payload = [s.model_dump(mode="json") for s in sessions]
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- clip .npz


def save_clip_npz(
    path: str | Path,
    clip: ClipArrays,
    feature_names: Iterable[str],
    extra: dict[str, object] | None = None,
) -> None:
    """Lưu một clip đặc trưng (``extra``: mảng phụ như timestamps, frame_indices)."""
    np.savez_compressed(
        path,
        features=clip.features.astype(np.float32),
        masks=clip.masks.astype(np.uint8),
        fps=np.float32(clip.fps),
        feature_names=np.asarray(list(feature_names)),
        **({} if clip.labels is None else {"labels": clip.labels.astype(np.int8)}),
        **{k: np.asarray(v) for k, v in (extra or {}).items()},
    )


def load_clip_npz(path: str | Path) -> ClipArrays:
    """Đọc và kiểm tra hình dạng một clip đặc trưng; ném ValueError nếu sai."""
    with np.load(path, allow_pickle=False) as z:
        missing = {"features", "masks", "fps"} - set(z.files)
        if missing:
            raise ValueError(f"thiếu khóa {sorted(missing)}")
        features, masks, fps = z["features"], z["masks"], float(z["fps"])
        labels = z["labels"] if "labels" in z.files else None
    n = features.shape[0]
    if features.ndim != 2 or features.shape[1] != NUM_FEATURES:
        raise ValueError(f"features phải có dạng (T, {NUM_FEATURES}), nhận {features.shape}")
    if masks.shape != (n, NUM_MASKS):
        raise ValueError(f"masks phải có dạng ({n}, {NUM_MASKS}), nhận {masks.shape}")
    if labels is not None and labels.shape != (n,):
        raise ValueError(f"labels phải có dạng ({n},), nhận {labels.shape}")
    if fps <= 0:
        raise ValueError("fps phải > 0")
    return ClipArrays(features=features, masks=masks, labels=labels, fps=fps)

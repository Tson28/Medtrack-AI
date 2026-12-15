"""Kiểm tra bộ dữ liệu: file thiếu, nhãn ngoài phạm vi, đoạn chồng lấn, mất cân bằng lớp, rò rỉ.

Lỗi (errors) làm bộ dữ liệu không dùng được; cảnh báo (warnings) chỉ để người dùng xem xét
(ví dụ mất cân bằng lớp là thông tin chứ không phải sai sót).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from medtrack.config import AppConfig, load_config
from medtrack.data.annotations import (
    Segment,
    SessionRecord,
    group_by_clip,
    load_clip_npz,
    read_segments_lenient,
)
from medtrack.data.splits import LeakageError, read_splits
from medtrack.features.spec import count_mask_violations
from medtrack.schemas import GROUND_TRUTH_OUTCOMES, Action

_MAX_SHOWN = 30


@dataclass
class ValidationReport:
    """Kết quả kiểm tra."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True nếu không có lỗi."""
        return not self.errors

    def format(self) -> str:
        """Văn bản tóm tắt cho CLI."""
        lines = [f"Validate: {len(self.errors)} lỗi, {len(self.warnings)} cảnh báo"]
        for title, items in (("LỖI", self.errors), ("CẢNH BÁO", self.warnings)):
            for msg in items[:_MAX_SHOWN]:
                lines.append(f"  [{title}] {msg}")
            if len(items) > _MAX_SHOWN:
                lines.append(f"  [{title}] ... và {len(items) - _MAX_SHOWN} mục nữa")
        return "\n".join(lines)


def _find_clip_file(root: Path, clip_dir: str, clip_id: str, exts: list[str]) -> Path | None:
    for ext in exts:
        p = root / clip_dir / f"{clip_id}{ext}"
        if p.is_file():
            return p
    return None


def _read_sessions_lenient(path: Path, report: ValidationReport) -> list[SessionRecord]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"Không đọc được {path.name}: {exc}")
        return []
    if not isinstance(data, list):
        report.errors.append(f"{path.name} phải là một danh sách bản ghi")
        return []
    sessions: list[SessionRecord] = []
    for i, item in enumerate(data):
        try:
            sessions.append(SessionRecord.model_validate(item))
        except ValidationError as exc:
            err = exc.errors()[0]
            loc = ".".join(str(p) for p in err["loc"])
            report.errors.append(f"{path.name}[{i}]: {loc or 'bản ghi'}: {err['msg']}")
    return sessions


def _check_segments(
    by_clip: dict[str, list[Segment]], cfg: AppConfig, report: ValidationReport
) -> None:
    tol_o = cfg.data.validation.overlap_tolerance_sec
    tol_g = cfg.data.validation.gap_tolerance_sec
    gaps: list[str] = []
    for clip_id, segs in by_clip.items():
        subjects = {s.subject_id for s in segs}
        if len(subjects) > 1:
            report.errors.append(f"Clip {clip_id}: nhiều subject_id khác nhau {sorted(subjects)}")
        for a, b in zip(segs, segs[1:], strict=False):
            if b.start_sec < a.end_sec - tol_o:
                report.errors.append(
                    f"Clip {clip_id}: đoạn chồng lấn "
                    f"[{a.start_sec:.2f}-{a.end_sec:.2f}] {a.label.value} và "
                    f"[{b.start_sec:.2f}-{b.end_sec:.2f}] {b.label.value}"
                )
            elif b.start_sec - a.end_sec > tol_g:
                gaps.append(f"{clip_id}@{a.end_sec:.2f}s")
    if gaps:
        report.warnings.append(
            f"{len(gaps)} khoảng trống giữa các đoạn (sẽ được gán 'idle'), ví dụ: "
            + ", ".join(gaps[:3])
        )


def _check_clips(
    root: Path,
    clip_ids: list[str],
    by_clip: dict[str, list[Segment]],
    cfg: AppConfig,
    report: ValidationReport,
) -> None:
    tol = cfg.data.validation.overlap_tolerance_sec
    for clip_id in clip_ids:
        path = _find_clip_file(root, cfg.data.clip_dir, clip_id, cfg.data.clip_extensions)
        if path is None:
            report.errors.append(f"Thiếu tệp clip cho {clip_id} trong {cfg.data.clip_dir}/")
            continue
        if path.suffix != ".npz":
            continue  # video: kiểm tra độ dài cần OpenCV, để GĐ 7
        try:
            clip = load_clip_npz(path)
        except (ValueError, OSError) as exc:
            report.errors.append(f"Clip {clip_id}: tệp .npz không hợp lệ: {exc}")
            continue
        if not np.isfinite(clip.features).all():
            report.errors.append(f"Clip {clip_id}: đặc trưng chứa NaN/Inf")
        n_bad = count_mask_violations(clip.features, clip.masks)
        if n_bad:
            report.errors.append(f"Clip {clip_id}: {n_bad} chỗ mask = 0 nhưng đặc trưng khác 0")
        if (
            clip.labels is not None
            and clip.labels.size
            and (clip.labels.min() < 0 or clip.labels.max() >= len(Action))
        ):
            report.errors.append(f"Clip {clip_id}: nhãn theo khung ngoài phạm vi")
        segs = by_clip.get(clip_id, [])
        if segs and segs[-1].end_sec > clip.duration_sec + tol + 1.0 / clip.fps:
            report.errors.append(
                f"Clip {clip_id}: đoạn kết thúc ở {segs[-1].end_sec:.2f}s vượt độ dài clip "
                f"{clip.duration_sec:.2f}s"
            )


def _check_sessions(
    sessions: list[SessionRecord],
    by_clip: dict[str, list[Segment]],
    cfg: AppConfig,
    report: ValidationReport,
) -> None:
    ids = Counter(s.session_id for s in sessions)
    for sid, n in ids.items():
        if n > 1:
            report.errors.append(f"session_id {sid!r} bị trùng {n} lần")
    max_t = cfg.data.validation.max_session_time_sec
    for s in sessions:
        if s.outcome.value not in GROUND_TRUTH_OUTCOMES:
            report.errors.append(
                f"Phiên {s.session_id}: outcome {s.outcome.value} không phải nhãn thật "
                "(NEEDS_REVIEW chỉ là đầu ra của hệ thống)"
            )
        if s.lighting not in cfg.data.lighting_values:
            report.errors.append(f"Phiên {s.session_id}: lighting {s.lighting!r} ngoài từ vựng")
        if s.camera_angle not in cfg.data.camera_angle_values:
            report.errors.append(
                f"Phiên {s.session_id}: camera_angle {s.camera_angle!r} ngoài từ vựng"
            )
        if s.pill_type not in cfg.data.pill_types:
            report.warnings.append(
                f"Phiên {s.session_id}: pill_type {s.pill_type!r} chưa có trong cấu hình"
            )
        if s.time_to_complete_sec is not None and s.time_to_complete_sec > max_t:
            report.warnings.append(
                f"Phiên {s.session_id}: time_to_complete_sec {s.time_to_complete_sec:.0f}s "
                f"vượt {max_t:.0f}s"
            )
        segs = by_clip.get(s.session_id)
        if not segs:
            report.warnings.append(
                f"Phiên {s.session_id}: không có nhãn đoạn trong annotations.csv"
            )
            continue
        if segs[0].subject_id != s.subject_id:
            report.errors.append(
                f"Phiên {s.session_id}: subject_id {s.subject_id!r} khác với annotations "
                f"({segs[0].subject_id!r})"
            )
        n_drink = sum(
            1
            for i, g in enumerate(segs)
            if g.label == Action.DRINK_WATER and (i == 0 or segs[i - 1].label != Action.DRINK_WATER)
        )
        if n_drink != s.num_sips:
            report.warnings.append(
                f"Phiên {s.session_id}: num_sips={s.num_sips} nhưng annotations có {n_drink} "
                "đoạn drink_water"
            )
    known = set(ids)
    for clip_id in by_clip:
        if clip_id not in known:
            report.errors.append(f"Clip {clip_id} có trong annotations.csv nhưng không có phiên")


def _class_stats(
    segments: list[Segment], sessions: list[SessionRecord], cfg: AppConfig, report: ValidationReport
) -> None:
    secs = {a.value: 0.0 for a in Action}
    for s in segments:
        secs[s.label.value] += s.end_sec - s.start_sec
    total = sum(secs.values())
    report.stats["class_seconds"] = {k: round(v, 3) for k, v in secs.items()}
    if total > 0:
        shares = {k: v / total for k, v in secs.items()}
        report.stats["class_share"] = {k: round(v, 4) for k, v in shares.items()}
        present = [v for v in secs.values() if v > 0]
        report.stats["class_imbalance_ratio"] = round(max(present) / min(present), 2)
        for label, share in shares.items():
            if share == 0:
                report.warnings.append(f"Lớp hành động {label!r} không có đoạn nào")
            elif share < cfg.data.validation.min_class_share:
                report.warnings.append(
                    f"Lớp hành động {label!r} chiếm {share:.2%} thời lượng "
                    f"(< {cfg.data.validation.min_class_share:.2%}): mất cân bằng"
                )
    outcomes = Counter(s.outcome.value for s in sessions)
    report.stats["outcome_counts"] = dict(outcomes)
    for name in sorted(GROUND_TRUTH_OUTCOMES):
        if sessions and outcomes.get(name, 0) == 0:
            report.warnings.append(f"Không có phiên nào với outcome {name}")


def _check_splits(
    root: Path, sessions: list[SessionRecord], cfg: AppConfig, report: ValidationReport
) -> None:
    path = root / cfg.data.splits_file
    if not path.is_file():
        report.warnings.append(f"Chưa có {cfg.data.splits_file}")
        return
    try:
        split = read_splits(path)
        split.assert_disjoint()
    except LeakageError as exc:
        report.errors.append(f"Rò rỉ giữa các tập: {exc}")
        return
    except (ValueError, OSError) as exc:
        report.errors.append(f"{cfg.data.splits_file} không hợp lệ: {exc}")
        return
    dataset_subjects = {s.subject_id for s in sessions}
    unknown = split.all_subjects - dataset_subjects
    if unknown:
        report.errors.append(f"splits chứa subject không có trong dữ liệu: {sorted(unknown)}")
    unassigned = dataset_subjects - split.all_subjects
    if unassigned:
        report.warnings.append(f"Subject chưa thuộc tập nào: {sorted(unassigned)}")
    report.stats["split_sizes"] = {
        name: len(getattr(split, name)) for name in ("train", "val", "test", "hard_test")
    }


def validate_dataset(root: str | Path, cfg: AppConfig | None = None) -> ValidationReport:
    """Kiểm tra toàn bộ bộ dữ liệu trong ``root``."""
    cfg = cfg or load_config()
    root = Path(root)
    report = ValidationReport()

    ann_path = root / cfg.data.annotations_file
    sess_path = root / cfg.data.sessions_file
    segments: list[Segment] = []
    if ann_path.is_file():
        segments, row_errors = read_segments_lenient(ann_path)
        report.errors += [f"{ann_path.name} {e}" for e in row_errors]
    else:
        report.errors.append(f"Thiếu {ann_path.name}")
    sessions: list[SessionRecord] = []
    if sess_path.is_file():
        sessions = _read_sessions_lenient(sess_path, report)
    else:
        report.errors.append(f"Thiếu {sess_path.name}")

    by_clip = group_by_clip(segments)
    _check_segments(by_clip, cfg, report)
    clip_ids = sorted(set(by_clip) | {s.session_id for s in sessions})
    _check_clips(root, clip_ids, by_clip, cfg, report)
    _check_sessions(sessions, by_clip, cfg, report)
    _class_stats(segments, sessions, cfg, report)
    _check_splits(root, sessions, cfg, report)

    report.stats["n_clips"] = len(clip_ids)
    report.stats["n_sessions"] = len(sessions)
    report.stats["n_subjects"] = len({s.subject_id for s in sessions})
    return report

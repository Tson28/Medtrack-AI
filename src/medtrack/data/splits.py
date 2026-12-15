"""Chia train/val/test và k-fold THEO subject_id; giữ riêng test khó; chống rò rỉ.

Nguyên tắc: một subject chỉ thuộc đúng một tập. Vì mọi clip của subject đi theo subject nên
các khung liền kề từ cùng một video luôn nằm cùng một tập.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from medtrack.config import DataConfig, HardConditions, SplitConfig
from medtrack.data.annotations import SessionRecord

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test", "hard_test")


class LeakageError(ValueError):
    """Một subject xuất hiện ở nhiều tập."""


class FoldAssignment(BaseModel):
    """Một fold của k-fold theo subject (chạy trên nhóm train + val)."""

    fold: int
    train: list[str]
    val: list[str]


class SplitAssignment(BaseModel):
    """Phân bổ subject vào các tập."""

    seed: int
    train: list[str] = Field(default_factory=list)
    val: list[str] = Field(default_factory=list)
    test: list[str] = Field(default_factory=list)
    hard_test: list[str] = Field(default_factory=list)
    folds: list[FoldAssignment] = Field(default_factory=list)

    @property
    def all_subjects(self) -> set[str]:
        """Mọi subject đã được phân bổ."""
        return {s for name in SPLIT_NAMES for s in getattr(self, name)}

    def subject_to_split(self) -> dict[str, str]:
        """Ánh xạ subject -> tên tập; ném LeakageError nếu có subject trùng."""
        mapping: dict[str, str] = {}
        for name in SPLIT_NAMES:
            for subj in getattr(self, name):
                if subj in mapping:
                    raise LeakageError(f"Subject {subj!r} có ở cả {mapping[subj]!r} và {name!r}")
                mapping[subj] = name
        return mapping

    def assert_disjoint(self) -> None:
        """Ném LeakageError nếu có rò rỉ giữa các tập hoặc trong các fold."""
        self.subject_to_split()
        pool = set(self.train) | set(self.val)
        for fd in self.folds:
            both = set(fd.train) & set(fd.val)
            if both:
                raise LeakageError(f"Fold {fd.fold}: subject {sorted(both)} có ở train và val")
            outside = (set(fd.train) | set(fd.val)) - pool
            if outside:
                raise LeakageError(
                    f"Fold {fd.fold}: subject {sorted(outside)} nằm ngoài nhóm train+val "
                    "(test/test khó không được dùng để huấn luyện hoặc chọn tham số)"
                )


def _largest_remainder(n: int, ratios: Sequence[float]) -> list[int]:
    """Chia n phần tử theo tỉ lệ, mỗi tập có tỉ lệ > 0 được ít nhất 1."""
    positive = [i for i, r in enumerate(ratios) if r > 0]
    if n < len(positive):
        raise ValueError(f"Quá ít subject ({n}) để chia thành {len(positive)} tập không rỗng")
    raw = [n * r for r in ratios]
    counts = [int(x) for x in raw]
    order = sorted(range(len(ratios)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    for i in positive:
        if counts[i] == 0:
            donor = max(range(len(counts)), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] += 1
    return counts


def select_hard_subjects(
    sessions: Iterable[SessionRecord], hard: HardConditions, n_hard: int, seed: int
) -> list[str]:
    """Chọn n_hard subject có tỉ lệ phiên thuộc điều kiện khó cao nhất (hòa thì theo seed)."""
    if n_hard <= 0:
        return []
    per_subject: dict[str, list[bool]] = {}
    for s in sessions:
        is_hard = s.lighting in hard.lighting or s.camera_angle in hard.camera_angle
        per_subject.setdefault(s.subject_id, []).append(is_hard)
    subjects = sorted(per_subject)
    if n_hard > len(subjects):
        raise ValueError("Số subject khó yêu cầu vượt quá số subject")
    tie = np.random.default_rng(seed).permutation(len(subjects))
    score = {s: float(np.mean(per_subject[s])) for s in subjects}
    ranked = sorted(range(len(subjects)), key=lambda i: (-score[subjects[i]], tie[i]))
    return sorted(subjects[i] for i in ranked[:n_hard])


def make_splits(
    subject_ids: Iterable[str],
    split: SplitConfig,
    seed: int,
    hard_subjects: Iterable[str] = (),
) -> SplitAssignment:
    """Chia subject thành train/val/test; ``hard_subjects`` được giữ riêng thành hard_test.

    Không tính k-fold ở đây (xem ``kfold_subjects`` và ``build_splits``).
    """
    all_ids = sorted(set(subject_ids))
    hard = sorted(set(hard_subjects))
    unknown = set(hard) - set(all_ids)
    if unknown:
        raise ValueError(f"hard_subjects không có trong danh sách subject: {sorted(unknown)}")
    rest = [s for s in all_ids if s not in set(hard)]
    rng = np.random.default_rng(seed)
    shuffled = [rest[i] for i in rng.permutation(len(rest))]
    counts = _largest_remainder(len(shuffled), [split.train, split.val, split.test])
    a, b = counts[0], counts[0] + counts[1]
    out = SplitAssignment(
        seed=seed,
        train=sorted(shuffled[:a]),
        val=sorted(shuffled[a:b]),
        test=sorted(shuffled[b:]),
        hard_test=hard,
    )
    out.assert_disjoint()
    return out


def kfold_subjects(subject_ids: Iterable[str], k: int, seed: int) -> list[FoldAssignment]:
    """k-fold theo subject: mỗi subject nằm ở val của đúng một fold."""
    pool = sorted(set(subject_ids))
    if k < 2:
        raise ValueError("k phải >= 2")
    if len(pool) < k:
        raise ValueError(f"Cần ít nhất {k} subject cho {k}-fold, hiện có {len(pool)}")
    rng = np.random.default_rng(seed)
    shuffled = [pool[i] for i in rng.permutation(len(pool))]
    folds: list[FoldAssignment] = []
    for f in range(k):
        val = sorted(shuffled[f::k])
        train = sorted(s for s in shuffled if s not in set(val))
        folds.append(FoldAssignment(fold=f, train=train, val=val))
    return folds


def build_splits(
    data_cfg: DataConfig, sessions: Sequence[SessionRecord], seed: int
) -> SplitAssignment:
    """Chọn test khó, chia train/val/test theo subject và tính k-fold trên train+val."""
    subjects = sorted({s.subject_id for s in sessions})
    hard = select_hard_subjects(
        sessions, data_cfg.hard_conditions, data_cfg.split.hard_test_subjects, seed
    )
    out = make_splits(subjects, data_cfg.split, seed, hard)
    pool = out.train + out.val
    if len(pool) >= data_cfg.split.kfold:
        out.folds = kfold_subjects(pool, data_cfg.split.kfold, seed)
    out.assert_disjoint()
    return out


def clip_to_split(split: SplitAssignment, sessions: Iterable[SessionRecord]) -> dict[str, str]:
    """Ánh xạ clip_id (= session_id) -> tên tập; ném KeyError nếu subject chưa được phân bổ."""
    mapping = split.subject_to_split()
    return {s.session_id: mapping[s.subject_id] for s in sessions}


def write_splits(path: str | Path, split: SplitAssignment) -> None:
    """Ghi splits.json."""
    Path(path).write_text(split.model_dump_json(indent=2), encoding="utf-8")


def read_splits(path: str | Path) -> SplitAssignment:
    """Đọc splits.json."""
    return SplitAssignment.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

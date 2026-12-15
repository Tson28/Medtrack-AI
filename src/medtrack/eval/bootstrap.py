"""Khoảng tin cậy bằng bootstrap lấy mẫu lại THEO NGƯỜI và kiểm định so sánh cặp.

Mỗi lần lấy mẫu chọn ngẫu nhiên có hoàn lại các NGƯỜI (không phải phiên), rồi lấy toàn bộ phiên
của những người đó (người được chọn hai lần thì phiên xuất hiện hai lần). Nhờ vậy phiên cùng một
người, vốn tương quan với nhau, không làm khoảng tin cậy hẹp giả tạo.

So sánh hai cấu hình trên CÙNG các phiên:
- ``paired_bootstrap``: khoảng tin cậy của hiệu chỉ số (B - A), cùng một mẫu người cho cả hai;
  p hai phía = 2 · min(P(hiệu <= 0), P(hiệu >= 0)) (cận trên 1).
- ``mcnemar``: trên đúng/sai từng phiên; dùng phép thử nhị thức chính xác (b + c < 25), ngược lại
  chi-bình phương có hiệu chỉnh liên tục. Lưu ý: McNemar coi các phiên độc lập (bỏ qua việc
  nhiều phiên cùng một người), nên paired bootstrap theo người là phép chính.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

MetricFn = Callable[[np.ndarray], float]  # nhận mảng chỉ số phiên -> giá trị chỉ số


@dataclass(frozen=True)
class CI:
    """Ước lượng điểm + khoảng tin cậy."""

    point: float
    lo: float
    hi: float
    n_resamples: int

    def fmt(self, digits: int = 3) -> str:
        return f"{self.point:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def _subject_index(subjects: Sequence[str]) -> list[np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(subjects):
        groups.setdefault(s, []).append(i)
    return [np.array(v, dtype=np.int64) for _, v in sorted(groups.items())]


def _resamples(subjects: Sequence[str], n: int, seed: int) -> list[np.ndarray]:
    groups = _subject_index(subjects)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), size=len(groups))
        out.append(np.concatenate([groups[j] for j in pick]))
    return out


def subject_bootstrap(
    subjects: Sequence[str], fn: MetricFn, n: int, seed: int, alpha: float = 0.05
) -> CI:
    """CI phân vị (1 - alpha) của ``fn`` khi lấy mẫu lại theo người."""
    if not subjects:
        raise ValueError("Không có phiên nào")
    point = float(fn(np.arange(len(subjects))))
    vals = np.array([fn(idx) for idx in _resamples(subjects, n, seed)], dtype=np.float64)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return CI(point, float(lo), float(hi), n)


@dataclass(frozen=True)
class PairedResult:
    """So sánh cặp B - A."""

    diff: CI
    p_value: float


def paired_bootstrap(
    subjects: Sequence[str], fn_a: MetricFn, fn_b: MetricFn, n: int, seed: int,
    alpha: float = 0.05,
) -> PairedResult:  # fmt: skip
    """Hiệu (B - A) với cùng mẫu người cho cả hai cấu hình."""
    all_idx = np.arange(len(subjects))
    point = float(fn_b(all_idx) - fn_a(all_idx))
    diffs = np.array(
        [fn_b(idx) - fn_a(idx) for idx in _resamples(subjects, n, seed)], dtype=np.float64
    )
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean())))
    return PairedResult(CI(point, float(lo), float(hi), n), p)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """McNemar trên đúng/sai từng phiên: b = A đúng B sai, c = A sai B đúng."""
    a = np.asarray(correct_a, dtype=bool)
    b_ = np.asarray(correct_b, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("Hai cấu hình phải có cùng số phiên")
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "method": "exact"}
    if n < 25:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        return {"b": b, "c": c, "p_value": min(1.0, 2 * tail), "method": "exact"}
    stat = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(stat / 2))  # chi2 1 bậc tự do
    return {"b": b, "c": c, "p_value": p, "method": "chi2_cc", "statistic": stat}

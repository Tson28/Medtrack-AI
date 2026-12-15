"""Đánh giá độ bền: chia kết quả theo điều kiện và báo mức giảm F1 so với toàn bộ tập đánh giá.

Các chiều (đặc tả mục 14):
    lighting      ánh sáng (sessions.json)
    camera_angle  góc camera (sessions.json)
    accessories   phụ kiện (khẩu trang/kính; trường tùy chọn ``accessories``; "none" nếu trống)
    person        người mới: tập test (người thường) so với hard_test (người giữ riêng, khó)
                  (mọi người ở test/hard_test đều KHÔNG có trong train vì chia theo người)
    pill          thuốc mới: loại thuốc (pill_type) không xuất hiện trong train so với đã gặp
Mỗi lát cắt: số phiên, macro-F1, accuracy, delta macro-F1 = lát cắt - toàn bộ. Lát cắt dưới
``MIN_N`` phiên bị đánh dấu "ít mẫu" (con số rất không ổn định).
"""

from __future__ import annotations

from typing import Any

from medtrack.config import AppConfig
from medtrack.eval.metrics import session_outcome_metrics

MIN_N = 10


def _slices(row: dict[str, Any], train_pills: set[str]) -> list[tuple[str, str]]:
    acc = row.get("accessories") or []
    out = [
        ("lighting", row["lighting"]),
        ("camera_angle", row["camera_angle"]),
        ("person", "người giữ riêng (hard_test)" if row["split"] == "hard_test" else row["split"]),
        ("pill", "thuốc mới" if row["pill_type"] not in train_pills else "thuốc đã gặp"),
    ]
    out += [("accessories", a) for a in acc] if acc else [("accessories", "none")]
    return out


def robustness_table(
    rows: list[dict[str, Any]], cfg: AppConfig, train_pills: set[str]
) -> list[dict[str, Any]]:
    """Bảng lát cắt (chiều, giá trị, n, macro-F1, accuracy, delta, ít mẫu)."""

    def score(rs: list[dict[str, Any]]) -> dict[str, Any]:
        return session_outcome_metrics(
            [r["y_true"] for r in rs], [r["y_pred"] for r in rs],
            [r["duration_sec"] for r in rs], cfg.alerts.alert_outcomes,
            cfg.fusion.objective.recall_targets,
        )  # fmt: skip

    if not rows:
        return []
    overall = score(rows)["macro_f1"]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        for key in _slices(r, train_pills):
            groups.setdefault(key, []).append(r)
    out = []
    for (dim, val), rs in sorted(groups.items()):
        m = score(rs)
        out.append({
            "dimension": dim, "value": val, "n": len(rs),
            "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
            "delta_macro_f1": m["macro_f1"] - overall, "few_samples": len(rs) < MIN_N,
        })  # fmt: skip
    return out


def missing_dimensions(table: list[dict[str, Any]]) -> list[str]:
    """Các chiều chỉ có một giá trị (không so sánh được), để ghi chú trong báo cáo."""
    vals: dict[str, set[str]] = {}
    for r in table:
        vals.setdefault(r["dimension"], set()).add(r["value"])
    return sorted(d for d, v in vals.items() if len(v) < 2)

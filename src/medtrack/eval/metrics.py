"""Chỉ số phân loại dùng chung (chỉ numpy): ma trận nhầm lẫn, P/R/F1 từng lớp, macro-F1, nhị phân.

Đã cài (GĐ 4): chỉ số phân loại cửa sổ (TCN) và phiên (mô hình khó nuốt).
Đã cài (GĐ 5): chỉ số cấp phiên + cảnh báo giả/giờ (``session_outcome_metrics``).
Chưa cài (GĐ 6 theo đặc tả): F1 theo đoạn, F1@IoU 0.5, FPS, chi phí VLM tổng hợp.

Quy ước macro-F1: trung bình F1 trên các lớp CÓ MẪU THẬT trong tập đánh giá (lớp vắng mặt bị loại,
giống nhãn ``labels`` mặc định theo ``y_true``). Lớp chỉ xuất hiện trong dự đoán vẫn làm giảm
precision của lớp thật bị nhầm sang nó nhưng không có F1 riêng trong trung bình.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassReport:
    """P/R/F1 và số mẫu thật của một lớp."""

    name: str
    precision: float
    recall: float
    f1: float
    support: int


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Ma trận (n_classes, n_classes): hàng = nhãn thật, cột = dự đoán."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError("y_true và y_pred phải cùng hình dạng")
    if yt.size and (min(yt.min(), yp.min()) < 0 or max(yt.max(), yp.max()) >= n_classes):
        raise ValueError(f"nhãn phải nằm trong [0, {n_classes})")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def per_class_report(cm: np.ndarray, names: list[str] | tuple[str, ...]) -> list[ClassReport]:
    """P/R/F1 từng lớp từ ma trận nhầm lẫn (0 khi mẫu số bằng 0)."""
    tp = np.diag(cm).astype(np.float64)
    pred = cm.sum(axis=0).astype(np.float64)
    true = cm.sum(axis=1).astype(np.float64)
    out = []
    for i, name in enumerate(names):
        p = tp[i] / pred[i] if pred[i] else 0.0
        r = tp[i] / true[i] if true[i] else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        out.append(ClassReport(str(name), float(p), float(r), float(f), int(true[i])))
    return out


def macro_f1(reports: list[ClassReport]) -> float:
    """Macro-F1 trên các lớp có mẫu thật; 0 nếu không có lớp nào."""
    vals = [r.f1 for r in reports if r.support > 0]
    return float(np.mean(vals)) if vals else 0.0


def classification_summary(
    y_true: np.ndarray, y_pred: np.ndarray, names: list[str] | tuple[str, ...]
) -> dict:
    """Từ điển JSON được: accuracy, macro_f1, per_class, confusion."""
    cm = confusion_matrix(y_true, y_pred, len(names))
    reps = per_class_report(cm, names)
    n = int(cm.sum())
    return {
        "n": n,
        "accuracy": float(np.trace(cm) / n) if n else 0.0,
        "macro_f1": macro_f1(reps),
        "per_class": [r.__dict__ for r in reps],
        "confusion": cm.tolist(),
        "labels": list(names),
    }


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """ROC-AUC (thống kê Mann-Whitney, xử lý hòa); None nếu chỉ có một lớp."""
    yt = np.asarray(y_true).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int(yt.sum()), int((~yt).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):  # hạng trung bình cho các giá trị hòa
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[yt].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_summary(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    """Chỉ số nhị phân tại ngưỡng: P, R, F1, accuracy, ROC-AUC, đếm TP/FP/FN/TN."""
    yt = np.asarray(y_true).astype(bool)
    yp = np.asarray(score, dtype=np.float64) >= threshold
    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum())
    tn = int((~yt & ~yp).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(yt),
        "n_pos": int(yt.sum()),
        "threshold": threshold,
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "accuracy": (tp + tn) / len(yt) if len(yt) else 0.0,
        "roc_auc": roc_auc(yt, score),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def session_outcome_metrics(
    y_true: list,
    y_pred: list,
    durations_sec: list[float],
    alert_outcomes: list,
    recall_targets: list,
) -> dict:
    """Chỉ số cấp phiên: P/R/F1 từng kết luận, macro-F1, recall các lớp ưu tiên, cảnh báo giả/giờ.

    Cảnh báo giả = phiên mà hệ thống phát cảnh báo (kết luận thuộc ``alert_outcomes``) trong khi
    kết luận thật là TAKEN không có gì bất thường. NEEDS_REVIEW (chỉ có ở dự đoán) được tính như một
    nhãn dự đoán: nó làm giảm recall của lớp thật và, nếu nằm trong alert_outcomes, là một cảnh báo.
    """
    from medtrack.schemas import Outcome

    labels = list(Outcome)
    idx = {o: i for i, o in enumerate(labels)}
    yt = np.array([idx[Outcome(o)] for o in y_true], dtype=np.int64)
    yp = np.array([idx[Outcome(o)] for o in y_pred], dtype=np.int64)
    s = classification_summary(yt, yp, [o.value for o in labels])
    per = {r["name"]: r for r in s["per_class"]}
    hours = float(sum(durations_sec)) / 3600.0
    alerts = {Outcome(o) for o in alert_outcomes}
    false_alerts = sum(
        1
        for t, p in zip(y_true, y_pred, strict=True)
        if Outcome(t) == Outcome.TAKEN and Outcome(p) in alerts
    )
    targets = [Outcome(o).value for o in recall_targets]
    return {
        "n": len(y_true),
        "accuracy": s["accuracy"],
        "macro_f1": s["macro_f1"],
        "per_class": per,
        "confusion": s["confusion"],
        "labels": s["labels"],
        "recall_targets": {t: per[t]["recall"] for t in targets},
        "mean_target_recall": float(np.mean([per[t]["recall"] for t in targets]))
        if targets
        else 0.0,
        "false_alerts": false_alerts,
        "hours": hours,
        "false_alerts_per_hour": false_alerts / hours if hours > 0 else 0.0,
        "n_needs_review": int(sum(Outcome(p) == Outcome.NEEDS_REVIEW for p in y_pred)),
    }


# --------------------------------------------------------------------------- theo đoạn (hành động)


def label_segments(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Các đoạn liên tiếp cùng nhãn: (nhãn, đầu, cuối) với [đầu, cuối)."""
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0:
        return []
    cut = np.flatnonzero(np.diff(y)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(y)]])
    return [(int(y[a]), int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def segmental_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    iou: float = 0.5,
    ignore: tuple[int, ...] = (),
) -> dict:
    """F1 theo đoạn @IoU (kiểu ED-TCN/MS-TCN): mỗi đoạn dự đoán khớp tối đa một đoạn thật cùng
    nhãn chưa được khớp có IoU lớn nhất >= ``iou``. Trả F1 từng lớp và macro (trên lớp có đoạn
    thật). Có thể bỏ qua lớp nền (ví dụ idle) qua ``ignore``.
    """
    gt = [s for s in label_segments(y_true) if s[0] not in ignore]
    pr = [s for s in label_segments(y_pred) if s[0] not in ignore]
    per: dict[int, dict[str, float]] = {}
    for c in range(n_classes):
        if c in ignore:
            continue
        g = [(a, b) for k, a, b in gt if k == c]
        p = [(a, b) for k, a, b in pr if k == c]
        used = [False] * len(g)
        tp = 0
        for a, b in p:
            best, j_best = 0.0, -1
            for j, (ga, gb) in enumerate(g):
                inter = max(0, min(b, gb) - max(a, ga))
                union = max(b, gb) - min(a, ga)
                v = inter / union if union else 0.0
                if v > best and not used[j]:
                    best, j_best = v, j
            if j_best >= 0 and best >= iou:
                used[j_best] = True
                tp += 1
        fp, fn = len(p) - tp, len(g) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  "n_true": len(g), "n_pred": len(p), "tp": tp}  # fmt: skip
    present = [v["f1"] for v in per.values() if v["n_true"] > 0]
    return {"per_class": per, "macro_f1": float(np.mean(present)) if present else 0.0}


def flag_metrics(true_flags: list[set], pred_flags: list[set]) -> dict:
    """Micro P/R/F1 của cờ khó nuốt trên mọi phiên (mỗi cặp phiên-cờ là một mẫu)."""
    tp = sum(len(t & p) for t, p in zip(true_flags, pred_flags, strict=True))
    fp = sum(len(p - t) for t, p in zip(true_flags, pred_flags, strict=True))
    fn = sum(len(t - p) for t, p in zip(true_flags, pred_flags, strict=True))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    exact = sum(t == p for t, p in zip(true_flags, pred_flags, strict=True))
    return {
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "exact_match": exact / len(true_flags) if true_flags else 0.0,
    }

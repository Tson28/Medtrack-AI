"""Huấn luyện và so sánh mô hình khó nuốt cấp phiên (GBM, logistic, luật ngưỡng).

Đầu ra trong ``out_dir``:
    session_features.csv     đặc trưng phiên + tập + nhãn của mọi phiên dùng
    models/<tên>.pkl         mô hình đã huấn luyện (luật cũng được lưu để dùng chung giao diện)
    importance.csv           mức quan trọng: native (gain / |hệ số|) và hoán vị (tăng Brier)
    metrics.json, report.md  chỉ số theo tập (val; test/hard_test chỉ khi ``final_test``)
    config_resolved.yaml, run_info.json

Nguồn chuỗi hành động (``action_source``):
    labels : nhãn khung thật, tức TCN hoàn hảo -> kết quả LẠC QUAN, chỉ để kiểm tra đường ống;
    tcn    : dự đoán của checkpoint TCN (``tcn_checkpoint``) cho MỌI tập, kể cả train, để mô hình
             khó nuốt học đúng phân bố đầu vào mà nó sẽ thấy khi chạy thật.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.dataset import LabeledClip, is_synthetic, load_split_clips
from medtrack.data.splits import SPLIT_NAMES
from medtrack.eval.metrics import binary_summary
from medtrack.features.session_features import SESSION_FEATURE_NAMES, compute_session_features
from medtrack.models.difficulty import (
    MODEL_NAMES,
    make_model,
    permutation_importance,
    save_model,
    session_target,
)
from medtrack.runinfo import seed_everything, snapshot_run
from medtrack.train.train_tcn import SYNTHETIC_WARNING

ORACLE_WARNING = (
    "Chuỗi hành động lấy từ NHÃN THẬT (như TCN hoàn hảo): kết quả lạc quan hơn khi chạy thật. "
    "Dùng --action-source tcn để đánh giá với dự đoán TCN."
)


@dataclass
class SessionTable:
    """Đặc trưng phiên của một tập."""

    x: np.ndarray
    y: np.ndarray
    session_ids: list[str]
    subject_ids: list[str]
    scenarios: list[str | None]


@dataclass
class SessionTrainResult:
    """Tóm tắt một lần huấn luyện."""

    out_dir: Path
    synthetic: bool
    action_source: str
    primary_model: str
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)  # model -> split -> chỉ số
    importance: dict[str, dict[str, Any]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)  # model -> lý do
    backends: dict[str, str] = field(default_factory=dict)  # gbm -> lightgbm | sklearn


class _TCNActions:
    """Dự đoán hành động theo khung từ checkpoint TCN (nạp torch lười)."""

    def __init__(self, checkpoint: str | Path, cfg: AppConfig) -> None:
        from medtrack.models.tcn import load_checkpoint

        self.model, self.norm, meta = load_checkpoint(str(checkpoint))
        self.cfg = cfg
        win = meta.get("window", {})
        if win and win.get("size_frames") != cfg.windowing.size_frames:
            raise ValueError("Kích thước cửa sổ của checkpoint TCN khác cấu hình hiện tại")

    def __call__(self, lc: LabeledClip) -> np.ndarray:
        from medtrack.features.windowing import make_windows
        from medtrack.models.tcn import predict_proba, window_probs_to_frames

        w = self.cfg.windowing
        wb = make_windows(lc.clip.features, lc.clip.masks, self.cfg, fps=lc.clip.fps)
        probs = predict_proba(self.model, self.norm, wb.x)
        frame = window_probs_to_frames(
            probs, wb.start_frames, lc.clip.n_frames, w.size_frames, w.stride_frames
        )
        if len(probs) == 0:  # clip ngắn hơn một cửa sổ: coi như idle
            from medtrack.schemas import ACTION_INDEX

            return np.full(lc.clip.n_frames, ACTION_INDEX["idle"], dtype=np.int64)
        return frame.argmax(axis=1)


def build_table(
    clips: list[LabeledClip], cfg: AppConfig, actions_fn: Callable[[LabeledClip], np.ndarray]
) -> SessionTable:
    """Tính đặc trưng phiên + nhãn cho một danh sách phiên."""
    rows = [
        compute_session_features(lc.clip.features, lc.clip.masks, actions_fn(lc), lc.clip.fps, cfg)
        for lc in clips
    ]
    x = np.array(rows, dtype=np.float64).reshape(len(clips), len(SESSION_FEATURE_NAMES))
    y = np.array([session_target(lc.record, cfg.difficulty.target) for lc in clips], np.int64)
    return SessionTable(
        x=x,
        y=y,
        session_ids=[lc.session_id for lc in clips],
        subject_ids=[lc.subject_id for lc in clips],
        scenarios=[lc.record.scenario for lc in clips],
    )


def train_session(
    data_dir: str | Path,
    out_dir: str | Path,
    cfg: AppConfig,
    models: tuple[str, ...] = MODEL_NAMES,
    action_source: str = "labels",
    tcn_checkpoint: str | Path | None = None,
    final_test: bool = False,
    log: Callable[[str], None] = print,
) -> SessionTrainResult:
    """Huấn luyện mô hình khó nuốt trên train; đánh giá val (và test nếu ``final_test``)."""
    if action_source not in ("labels", "tcn"):
        raise ValueError("action_source phải là labels hoặc tcn")
    if action_source == "tcn" and tcn_checkpoint is None:
        raise ValueError("action_source=tcn cần tcn_checkpoint")
    bad = [m for m in models if m not in MODEL_NAMES]
    if bad:
        raise ValueError(f"mô hình không hợp lệ {bad}; chọn trong {MODEL_NAMES}")
    out = Path(out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.project.seed)
    synthetic = is_synthetic(data_dir)

    def labels_fn(lc: LabeledClip) -> np.ndarray:
        return lc.labels

    actions_fn = labels_fn if action_source == "labels" else _TCNActions(tcn_checkpoint, cfg)
    splits = load_split_clips(data_dir, cfg)
    if not splits["train"] or not splits["val"]:
        raise ValueError("Cần ít nhất một phiên ở cả train và val (xem splits.json)")
    eval_names = ("val", "test", "hard_test") if final_test else ("val",)
    tables = {
        name: build_table(splits[name], cfg, actions_fn)
        for name in ("train", *eval_names)
        if splits[name]
    }
    tr = tables["train"]
    log(
        "Phiên: " + ", ".join(f"{k}={len(v.y)} (dương {int(v.y.sum())})" for k, v in tables.items())
    )
    if tr.y.sum() < 5 or (len(tr.y) - tr.y.sum()) < 5:
        log("CẢNH BÁO: train có rất ít mẫu mỗi lớp; mọi chỉ số rất không ổn định")
    _write_table(out / "session_features.csv", tables)

    res = SessionTrainResult(
        out_dir=out,
        synthetic=synthetic,
        action_source=action_source,
        primary_model=cfg.difficulty.model,
    )
    thr = cfg.difficulty.threshold
    for name in models:
        model = make_model(name, cfg)
        try:
            model.fit(tr.x, tr.y)
        except ValueError as exc:
            res.skipped[name] = str(exc)
            log(f"Bỏ qua {name}: {exc}")
            continue
        if hasattr(model, "backend"):
            res.backends[name] = model.backend
        save_model(
            out / "models" / f"{name}.pkl",
            model,
            {"target": cfg.difficulty.target, "threshold": thr, "synthetic_data": synthetic,
             "action_source": action_source},
        )  # fmt: skip
        res.metrics[name] = {
            split: binary_summary(t.y, model.predict_proba(t.x), thr) for split, t in tables.items()
        }
        if cfg.difficulty.compute_importance:
            res.importance[name] = {
                "native": model.native_importance(),
                "permutation_val": permutation_importance(
                    model,
                    tables["val"].x,
                    tables["val"].y,
                    cfg.difficulty.permutation_repeats,
                    cfg.project.seed,
                ),
            }
        v = res.metrics[name]["val"]
        auc = "n/a" if v["roc_auc"] is None else f"{v['roc_auc']:.3f}"
        log(f"{name:9s} val: F1={v['f1']:.3f} P={v['precision']:.3f} R={v['recall']:.3f} AUC={auc}")
    _write_outputs(res, cfg, data_dir, final_test, tables)
    return res


def _write_table(path: Path, tables: dict[str, SessionTable]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "session_id", "subject_id", "scenario", "y", *SESSION_FEATURE_NAMES])
        for split, t in tables.items():
            for i in range(len(t.y)):
                w.writerow(
                    [split, t.session_ids[i], t.subject_ids[i], t.scenarios[i] or "", int(t.y[i])]
                    + [f"{v:.6g}" for v in t.x[i]]
                )


def _write_outputs(
    res: SessionTrainResult,
    cfg: AppConfig,
    data_dir: str | Path,
    final_test: bool,
    tables: dict[str, SessionTable],
) -> None:
    out = res.out_dir
    rows = []
    for model, imp in res.importance.items():
        for feat in SESSION_FEATURE_NAMES:
            native = imp["native"]
            perm = imp["permutation_val"][feat]
            rows.append([model, feat, "" if native is None else f"{native[feat]:.6g}",
                         f"{perm['mean']:.6g}", f"{perm['std']:.6g}"])  # fmt: skip
    with (out / "importance.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "feature", "native", "perm_brier_increase_mean", "perm_std"])
        w.writerows(rows)
    payload = {
        "synthetic_data": res.synthetic,
        "warning": SYNTHETIC_WARNING if res.synthetic else None,
        "action_source": res.action_source,
        "oracle_warning": ORACLE_WARNING if res.action_source == "labels" else None,
        "target": cfg.difficulty.target,
        "threshold": cfg.difficulty.threshold,
        "primary_model": res.primary_model,
        "final_test": final_test,
        "n_sessions": {k: len(v.y) for k, v in tables.items()},
        "n_positive": {k: int(v.y.sum()) for k, v in tables.items()},
        "models": res.metrics,
        "skipped": res.skipped,
        "backends": res.backends,
        "importance": res.importance,
    }
    (out / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "report.md").write_text(render_report(res, payload), encoding="utf-8")
    snapshot_run(
        cfg,
        out,
        command=f"medtrack train-session {data_dir}",
        extra={"synthetic_data": res.synthetic, "action_source": res.action_source},
    )


def render_report(res: SessionTrainResult, payload: dict[str, Any]) -> str:
    """Báo cáo Markdown: cảnh báo, bảng F1/P/R/AUC theo mô hình và tập, top mức quan trọng."""
    lines = ["# Mô hình khó nuốt cấp phiên: báo cáo", ""]
    if res.synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    if res.action_source == "labels":
        lines += [f"> {ORACLE_WARNING}", ""]
    lines += [
        f"- Nhãn dương: `{payload['target']}`; ngưỡng xác suất {payload['threshold']}",
        f"- Mô hình chính theo cấu hình: `{res.primary_model}`",
        "- Thư viện GBM: " + (", ".join(f"`{v}`" for v in res.backends.values()) or "không dùng"),
        "- Số phiên (dương): "
        + ", ".join(
            f"{k}={n} ({payload['n_positive'][k]})" for k, n in payload["n_sessions"].items()
        ),
        "- test/hard_test: "
        + ("có đánh giá (--final-test)" if payload["final_test"] else "CHƯA đánh giá"),
        "",
        "| Mô hình | Tập | F1 | P | R | ROC-AUC | TP/FP/FN/TN |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, by_split in res.metrics.items():
        for split in (*[s for s in SPLIT_NAMES if s != "train"], "train"):
            m = by_split.get(split)
            if m is None:
                continue
            auc = "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
            lines.append(
                f"| {model} | {split} | {m['f1']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} "
                f"| {auc} | {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']} |"
            )
    lines += ["", "Số trên train luôn lạc quan; chỉ để so với val.", ""]
    for name, reason in res.skipped.items():
        lines.append(f"- Bỏ qua `{name}`: {reason}")
    for model, imp in res.importance.items():
        perm = imp["permutation_val"]
        top = sorted(perm.items(), key=lambda kv: kv[1]["mean"], reverse=True)[:5]
        lines += [
            f"## Mức quan trọng: {model}",
            "",
            "Hoán vị trên val (tăng Brier khi xáo trộn cột; > 0 là có ích), 5 cột đầu:",
            "",
        ]
        lines += [f"- `{k}`: {v['mean']:+.4f} (± {v['std']:.4f})" for k, v in top]
        if imp["native"] is not None:
            nat = sorted(imp["native"].items(), key=lambda kv: kv[1], reverse=True)[:5]
            kind = "gain" if model == "gbm" else "|hệ số| chuẩn hóa"
            lines += ["", f"Native ({kind}): " + ", ".join(f"`{k}`={v:.3g}" for k, v in nat)]
        lines.append("")
    return "\n".join(lines)

"""Huấn luyện TCN nhận dạng hành động; early stopping theo macro-F1 trên validation.

Đầu ra trong ``out_dir``:
    best.pt              checkpoint tốt nhất (trạng thái mô hình, cấu hình TCN, bộ chuẩn hóa, nhãn)
    history.csv          loss train và chỉ số validation theo epoch
    metrics.json         chỉ số theo tập (val; test/hard_test chỉ khi ``final_test``)
    report.md            báo cáo đọc được, có cảnh báo khi dữ liệu là TỔNG HỢP
    config_resolved.yaml, run_info.json   (cấu hình + git hash, xem runinfo.snapshot_run)

test và hard_test chỉ được đánh giá với ``final_test=True`` (sau khi đã khóa mọi lựa chọn trên val).
"""

from __future__ import annotations

import copy
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from medtrack.config import AppConfig
from medtrack.data.dataset import LabeledClip, is_synthetic, load_split_clips
from medtrack.eval.metrics import classification_summary
from medtrack.features.spec import FEATURE_NAMES, NUM_INPUT_DIMS
from medtrack.features.windowing import make_windows
from medtrack.models.tcn import (
    TCN,
    FeatureNormalizer,
    add_noise,
    augment_window,
    class_weights,
    make_loss,
    predict_proba,
    save_checkpoint,
)
from medtrack.runinfo import seed_everything, snapshot_run
from medtrack.schemas import ACTION_LABELS, NUM_ACTIONS

SYNTHETIC_WARNING = (
    "DỮ LIỆU TỔNG HỢP: các chỉ số dưới đây CHỈ dùng để kiểm tra đường ống (code chạy đúng từ đầu "
    "đến cuối). Chúng KHÔNG phản ánh hiệu năng trên video thật và không được đưa vào báo cáo."
)


@dataclass
class WindowSet:
    """Các cửa sổ của một tập."""

    x: np.ndarray  # (N, T, NUM_INPUT_DIMS) thô
    y: np.ndarray  # (N,)
    n_noisy_dropped: int = 0

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class TCNTrainResult:
    """Tóm tắt một lần huấn luyện."""

    out_dir: Path
    checkpoint: Path
    best_epoch: int
    best_val_macro_f1: float
    epochs_run: int
    stopped_early: bool
    synthetic: bool
    metrics: dict[str, Any] = field(default_factory=dict)


def build_windows(clips: list[LabeledClip], cfg: AppConfig, drop_noisy: bool) -> WindowSet:
    """Cắt mọi clip thành cửa sổ có nhãn (nhãn đa số; bỏ cửa sổ nhiễu ở biên nếu yêu cầu)."""
    xs, ys, dropped = [], [], 0
    for lc in clips:
        wb = make_windows(
            lc.clip.features,
            lc.clip.masks,
            cfg,
            labels=lc.labels,
            clip_id=lc.session_id,
            subject_id=lc.subject_id,
            fps=lc.clip.fps,
        )
        keep = ~wb.noisy if drop_noisy else np.ones(len(wb), dtype=bool)
        dropped += int((~keep).sum())
        xs.append(wb.x[keep])
        ys.append(wb.y[keep])
    size = cfg.windowing.size_frames
    x = np.concatenate(xs) if xs else np.zeros((0, size, NUM_INPUT_DIMS), np.float32)
    y = np.concatenate(ys).astype(np.int64) if ys else np.zeros(0, np.int64)
    return WindowSet(x=x, y=y, n_noisy_dropped=dropped)


def _evaluate(model: TCN, norm: FeatureNormalizer, ws: WindowSet) -> dict[str, Any]:
    probs = predict_proba(model, norm, ws.x)
    pred = probs.argmax(axis=1) if len(probs) else np.zeros(0, np.int64)
    out = classification_summary(ws.y, pred, ACTION_LABELS)
    out["n_noisy_dropped"] = ws.n_noisy_dropped
    return out


def train_tcn(
    data_dir: str | Path,
    out_dir: str | Path,
    cfg: AppConfig,
    max_epochs: int | None = None,
    patience: int | None = None,
    final_test: bool = False,
    log: Callable[[str], None] = print,
) -> TCNTrainResult:
    """Huấn luyện TCN trên train, chọn epoch theo macro-F1 của val, lưu checkpoint + báo cáo."""
    tc = cfg.tcn
    max_epochs = tc.max_epochs if max_epochs is None else max_epochs
    patience = tc.early_stopping_patience if patience is None else patience
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.project.seed
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    synthetic = is_synthetic(data_dir)

    splits = load_split_clips(data_dir, cfg)
    if not splits["train"] or not splits["val"]:
        raise ValueError("Cần ít nhất một phiên ở cả train và val (xem splits.json)")
    sets = {
        name: build_windows(clips, cfg, tc.drop_noisy_windows)
        for name, clips in splits.items()
        if clips and (name in ("train", "val") or final_test)
    }
    train, val = sets["train"], sets["val"]
    if len(train) == 0 or len(val) == 0:
        raise ValueError("Không có cửa sổ đầy đủ nào ở train hoặc val (clip quá ngắn?)")
    log(
        f"Cửa sổ: train={len(train)} val={len(val)} "
        f"(bỏ {train.n_noisy_dropped + val.n_noisy_dropped} cửa sổ nhãn nhiễu ở biên)"
    )
    missing = [ACTION_LABELS[c] for c in range(NUM_ACTIONS) if not (train.y == c).any()]
    if missing:
        log(f"CẢNH BÁO: train không có lớp {missing}; mô hình không học được các lớp này")

    norm = FeatureNormalizer.fit(train.x)
    weights = class_weights(train.y, NUM_ACTIONS, tc.class_weighting)
    model = TCN(tc)
    loss_fn = make_loss(tc, weights)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)

    history: list[dict[str, float]] = []
    best_f1, best_epoch, bad = -1.0, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    stopped_early = False
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        total, n_seen = 0.0, 0
        for i in range(0, len(order), tc.batch_size):
            idx = order[i : i + tc.batch_size]
            xb = np.stack([augment_window(train.x[j], tc.augment, rng) for j in idx])
            xb = add_noise(norm.transform(xb), tc.augment.noise_std, rng)
            logits = model(torch.from_numpy(xb))
            loss = loss_fn(logits, torch.from_numpy(train.y[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)
        ev = _evaluate(model, norm, val)
        row = {
            "epoch": epoch,
            "train_loss": total / max(n_seen, 1),
            "val_macro_f1": ev["macro_f1"],
            "val_accuracy": ev["accuracy"],
        }
        history.append(row)
        improved = ev["macro_f1"] > best_f1 + 1e-9
        if improved:
            best_f1, best_epoch, bad = ev["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        log(
            f"epoch {epoch:3d}  loss={row['train_loss']:.4f}  val_macroF1={ev['macro_f1']:.3f}"
            f"{'  *' if improved else ''}"
        )
        if bad >= patience:
            stopped_early = True
            log(
                f"Dừng sớm: {patience} epoch không cải thiện macro-F1 val "
                f"(tốt nhất epoch {best_epoch})"
            )
            break

    model.load_state_dict(best_state)
    ckpt = out / "best.pt"
    meta = {
        "normalizer": norm.to_dict(),
        "action_labels": list(ACTION_LABELS),
        "feature_names": list(FEATURE_NAMES),
        "num_input_dims": NUM_INPUT_DIMS,
        "window": {
            "size_frames": cfg.windowing.size_frames,
            "stride_frames": cfg.windowing.stride_frames,
            "fps": cfg.video.fps,
        },
        "best_epoch": best_epoch,
        "val_macro_f1": best_f1,
        "class_weights": weights.tolist(),
        "synthetic_data": synthetic,
        "seed": seed,
    }
    save_checkpoint(str(ckpt), model, tc, meta)

    metrics = {name: _evaluate(model, norm, ws) for name, ws in sets.items() if name != "train"}
    metrics["train"] = _evaluate(model, norm, train)
    result = TCNTrainResult(
        out_dir=out,
        checkpoint=ckpt,
        best_epoch=best_epoch,
        best_val_macro_f1=best_f1,
        epochs_run=epoch,
        stopped_early=stopped_early,
        synthetic=synthetic,
        metrics=metrics,
    )
    _write_outputs(result, history, cfg, data_dir, final_test)
    return result


def _write_outputs(
    res: TCNTrainResult,
    history: list[dict[str, float]],
    cfg: AppConfig,
    data_dir: str | Path,
    final_test: bool,
) -> None:
    out = res.out_dir
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]) if history else ["epoch"])
        w.writeheader()
        w.writerows(history)
    payload = {
        "synthetic_data": res.synthetic,
        "warning": SYNTHETIC_WARNING if res.synthetic else None,
        "best_epoch": res.best_epoch,
        "epochs_run": res.epochs_run,
        "stopped_early": res.stopped_early,
        "selection_metric": "val macro-F1",
        "final_test": final_test,
        "splits": res.metrics,
    }
    (out / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "report.md").write_text(render_report(res, final_test), encoding="utf-8")
    snapshot_run(
        cfg,
        out,
        command=f"medtrack train-tcn {data_dir}",
        extra={"synthetic_data": res.synthetic, "best_epoch": res.best_epoch},
    )


def render_report(res: TCNTrainResult, final_test: bool) -> str:
    """Báo cáo Markdown: cảnh báo dữ liệu, bảng P/R/F1 từng lớp, ma trận nhầm lẫn của val."""
    lines = ["# TCN nhận dạng hành động: báo cáo huấn luyện", ""]
    if res.synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [
        f"- Epoch tốt nhất: {res.best_epoch} / {res.epochs_run} đã chạy"
        f"{' (dừng sớm)' if res.stopped_early else ''}",
        "- Tiêu chí chọn: macro-F1 trên val (trung bình các lớp có mẫu thật)",
        f"- test/hard_test: {'có đánh giá (--final-test)' if final_test else 'CHƯA đánh giá'}",
        "",
    ]
    for name in ("val", "test", "hard_test", "train"):
        m = res.metrics.get(name)
        if m is None:
            continue
        lines += [
            f"## {name}",
            "",
            f"{m['n']} cửa sổ, macro-F1 = {m['macro_f1']:.3f}, accuracy = {m['accuracy']:.3f}",
            "",
        ]
        if name == "train":
            lines += ["(Chỉ để so với val; số trên train luôn lạc quan.)", ""]
            continue
        lines += ["| Lớp | P | R | F1 | Số mẫu |", "|---|---|---|---|---|"]
        for r in m["per_class"]:
            lines.append(
                f"| {r['name']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} "
                f"| {r['support']} |"
            )
        lines += ["", "Ma trận nhầm lẫn (hàng = thật, cột = dự đoán):", ""]
        short = [lab[:8] for lab in m["labels"]]
        lines.append("| | " + " | ".join(short) + " |")
        lines.append("|---" * (len(short) + 1) + "|")
        for lab, row in zip(short, m["confusion"], strict=True):
            lines.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
        lines.append("")
    return "\n".join(lines)

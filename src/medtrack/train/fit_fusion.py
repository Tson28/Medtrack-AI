"""Học trọng số stacking Wf và chọn tau_m, lam, k trên VALIDATION (grid search).

Với mỗi k (số cửa sổ liên tiếp khi gộp p_act): học Wf trên val; với mỗi (tau_m, lam): chạy gate
trên val (gọi VLM nếu có backend, kết quả VLM được nhớ theo phiên). Mục tiêu (fusion.objective):
recall trung bình cao nhất của các lớp ưu tiên (MISSED, DIFFICULTY_SWALLOWING) trong các tổ hợp có
cảnh báo giả/giờ <= max_false_alerts_per_hour; hòa thì macro-F1 cao hơn, rồi ít lần gọi VLM hơn.
Không tổ hợp nào đạt ràng buộc: chọn tổ hợp ít cảnh báo giả/giờ nhất và ghi cảnh báo.

Lưu ý trung thực:
- Wf được học và đánh giá trên CÙNG tập val, nên chỉ số val ở đây lạc quan. Con số đáng tin là
  của test, chỉ chạy một lần với ``final_test`` sau khi đã khóa mọi tham số.
- Không có VLM thì tau_m và lam không ảnh hưởng gì; chúng được giữ ở giá trị cấu hình.

Đầu ra: fusion_params.json (dùng cho ``medtrack run --fusion``), grid.csv, metrics.json, report.md.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.dataset import LabeledClip, is_synthetic, load_split_clips
from medtrack.eval.metrics import session_outcome_metrics
from medtrack.features.windowing import make_windows
from medtrack.fusion.decision_gate import (
    OUTCOME_POS,
    DecisionGate,
    GateParams,
    StackingModel,
)
from medtrack.runinfo import seed_everything, snapshot_run
from medtrack.runtime.session import Models, SessionAnalysis, SessionPipeline
from medtrack.schemas import NUM_ACTIONS, Outcome, VLMResult
from medtrack.train.train_tcn import SYNTHETIC_WARNING
from medtrack.vlm.base import VLMBackend

IN_SAMPLE_WARNING = (
    "Wf được học và chấm điểm trên cùng tập val: chỉ số val ở đây lạc quan. "
    "Chỉ số đáng tin là của test (--final-test, chạy một lần sau khi khóa tham số)."
)


@dataclass
class SessionCase:
    """Một phiên đã phân tích + nhãn thật."""

    clip: LabeledClip
    analysis: SessionAnalysis

    @property
    def y(self) -> Outcome:
        return self.clip.record.outcome

    @property
    def duration(self) -> float:
        return self.analysis.n_frames / self.analysis.fps


def oracle_window_probs(lc: LabeledClip, cfg: AppConfig) -> np.ndarray:
    """Xác suất one-hot theo nhãn đa số của cửa sổ (như TCN hoàn hảo; chỉ để kiểm tra đường ống)."""
    wb = make_windows(lc.clip.features, lc.clip.masks, cfg, labels=lc.labels, fps=lc.clip.fps)
    return np.eye(NUM_ACTIONS)[wb.y]


def analyze_clips(
    clips: list[LabeledClip], pipeline: SessionPipeline, action_source: str
) -> list[SessionCase]:
    """Phân tích từng phiên (FSM, p_act, p_sess) theo nguồn hành động (tcn | labels | none)."""
    out = []
    for lc in clips:
        if action_source == "labels":
            a = pipeline.analyze(
                lc.clip.features, lc.clip.masks, lc.clip.fps,
                window_probs=oracle_window_probs(lc, pipeline.cfg), use_tcn=False,
                frame_probs=np.eye(NUM_ACTIONS)[lc.labels],
            )  # fmt: skip
        else:
            a = pipeline.analyze(
                lc.clip.features, lc.clip.masks, lc.clip.fps, use_tcn=action_source == "tcn"
            )
        out.append(SessionCase(lc, a))
    return out


def evaluate(
    cases: list[SessionCase],
    gate: DecisionGate,
    cfg: AppConfig,
    vlm_fn: Callable[[SessionCase], VLMResult | None] | None,
) -> tuple[dict[str, Any], list[Outcome]]:
    """Chạy gate trên các phiên và tính chỉ số cấp phiên."""
    preds, n_vlm = [], 0
    for c in cases:
        prep = gate.prepare(c.analysis.inputs)
        vlm = None
        if prep.wants_vlm and vlm_fn is not None:
            vlm = vlm_fn(c)
            n_vlm += 1
        preds.append(gate.finalize(prep, vlm).outcome)
    m = session_outcome_metrics(
        [c.y for c in cases],
        preds,
        [c.duration for c in cases],
        cfg.alerts.alert_outcomes,
        cfg.fusion.objective.recall_targets,
    )
    m["n_vlm_calls"] = n_vlm
    return m, preds


def _score(m: dict[str, Any]) -> tuple[float, float, int]:
    return (m["mean_target_recall"], m["macro_f1"], -m["n_vlm_calls"])


def grid_search(
    val: list[SessionCase],
    y: np.ndarray,
    cfg: AppConfig,
    vlm_fn: Callable[[SessionCase], VLMResult | None] | None,
    log: Callable[[str], None] = print,
) -> tuple[GateParams, StackingModel, dict[str, Any], list[dict[str, Any]], bool]:
    """Học Wf theo từng k và chọn (k, tau_m, lam) trên ``val``.

    Trả về (tham số, stacking, chỉ số val, bảng lưới, có đạt ràng buộc cảnh báo giả/giờ không).
    """
    g = cfg.fusion.grid
    taus = g.tau_m if vlm_fn is not None else [cfg.fusion.tau_m]
    lams = g.lam if vlm_fn is not None else [cfg.fusion.lam]
    rows: list[dict[str, Any]] = []
    best: tuple[Any, ...] | None = None
    max_fa = cfg.fusion.objective.max_false_alerts_per_hour
    for k in g.k_consecutive:
        base = DecisionGate(cfg, None, GateParams(cfg.fusion.tau_m, cfg.fusion.lam, k))
        x = np.stack([base.features(c.analysis.inputs)[0] for c in val])
        try:
            stack = StackingModel.fit(x, y, cfg.fusion.stacking)
        except ValueError as exc:
            log(f"k={k}: không học được stacking ({exc}); dùng trọng số khởi tạo")
            stack = StackingModel.prior()
        for tau, lam in product(taus, lams):
            params = GateParams(tau, lam, k)
            m, _ = evaluate(val, DecisionGate(cfg, stack, params), cfg, vlm_fn)
            ok = m["false_alerts_per_hour"] <= max_fa
            rows.append({"k": k, "tau_m": tau, "lam": lam, "feasible": ok,
                         "mean_target_recall": m["mean_target_recall"], "macro_f1": m["macro_f1"],
                         "false_alerts_per_hour": m["false_alerts_per_hour"],
                         "n_vlm_calls": m["n_vlm_calls"]})  # fmt: skip
            key = (ok, *_score(m)) if ok else (ok, -m["false_alerts_per_hour"], *_score(m))
            if best is None or key > best[0]:
                best = (key, params, stack, m)
    assert best is not None
    _, params, stack, val_m = best
    feasible = bool(best[0][0])
    if not feasible:
        log(f"CẢNH BÁO: không tổ hợp nào đạt <= {max_fa} cảnh báo giả/giờ; chọn tổ hợp ít nhất")
    return params, stack, val_m, rows, feasible


def fit_fusion(
    data_dir: str | Path,
    out_dir: str | Path,
    cfg: AppConfig,
    models: Models,
    vlm: VLMBackend | None = None,
    action_source: str = "tcn",
    final_test: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Grid search trên val; ghi fusion_params.json và báo cáo. Trả về payload metrics."""
    if action_source not in ("tcn", "labels", "none"):
        raise ValueError("action_source phải là tcn | labels | none")
    if action_source == "tcn" and models.tcn is None:
        raise ValueError("action_source=tcn cần checkpoint TCN")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.project.seed)
    synthetic = is_synthetic(data_dir)
    splits = load_split_clips(data_dir, cfg)
    if not splits["val"]:
        raise ValueError("Không có phiên nào ở val")
    pipeline = SessionPipeline(cfg, models, vlm=None)
    val = analyze_clips(splits["val"], pipeline, action_source)
    y = np.array([OUTCOME_POS[c.y] for c in val], dtype=np.int64)
    log(f"val: {len(val)} phiên; nhãn: " + ", ".join(
        f"{o.value}={int((y == i).sum())}" for o, i in OUTCOME_POS.items()))  # fmt: skip

    vlm_cache: dict[str, VLMResult | None] = {}

    def vlm_fn(c: SessionCase) -> VLMResult | None:
        if vlm is None:
            return None
        sid = c.clip.session_id
        if sid not in vlm_cache:
            vlm_cache[sid] = SessionPipeline(cfg, models, vlm).call_vlm(
                pipeline.keyframes(c.analysis), None
            )
        return vlm_cache[sid]

    params, stack, val_m, rows, feasible = grid_search(val, y, cfg, vlm_fn if vlm else None, log)
    max_fa = cfg.fusion.objective.max_false_alerts_per_hour
    log(f"Chọn k={params.k_consecutive}, tau_m={params.tau_m}, lam={params.lam}: "
        f"recall ưu tiên={val_m['mean_target_recall']:.3f}, macro-F1={val_m['macro_f1']:.3f}, "
        f"cảnh báo giả/giờ={val_m['false_alerts_per_hour']:.2f}")  # fmt: skip
    metrics: dict[str, Any] = {"val": val_m}
    if final_test:
        for name in ("test", "hard_test"):
            if splits[name]:
                cases = analyze_clips(splits[name], pipeline, action_source)
                metrics[name], _ = evaluate(
                    cases, DecisionGate(cfg, stack, params), cfg, vlm_fn if vlm else None
                )

    payload = {
        "synthetic_data": synthetic,
        "warning": SYNTHETIC_WARNING if synthetic else None,
        "in_sample_warning": IN_SAMPLE_WARNING,
        "action_source": action_source,
        "vlm": None if vlm is None else vlm.name,
        "feasible": feasible,
        "max_false_alerts_per_hour": max_fa,
        "final_test": final_test,
        "params": {"tau_m": params.tau_m, "lam": params.lam, "k_consecutive": params.k_consecutive},
        "metrics": metrics,
    }
    fusion_params = {
        "stacking": stack.to_dict(),
        "params": payload["params"],
        "synthetic_data": synthetic,
        "action_source": action_source,
        "model_files": models.files,
    }
    (out / "fusion_params.json").write_text(
        json.dumps(fusion_params, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out / "grid.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "report.md").write_text(render_report(payload), encoding="utf-8")
    snapshot_run(cfg, out, command=f"medtrack fit-fusion {data_dir}",
                 extra={"synthetic_data": synthetic, "action_source": action_source})  # fmt: skip
    return payload


def render_report(payload: dict[str, Any]) -> str:
    """Báo cáo Markdown của fit_fusion."""
    lines = ["# Decision gate: chọn tham số trên validation", ""]
    if payload["synthetic_data"]:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [f"> {IN_SAMPLE_WARNING}", ""]
    p = payload["params"]
    lines += [
        f"- Nguồn hành động: `{payload['action_source']}`; VLM: `{payload['vlm'] or 'tắt'}`",
        f"- Tham số chọn: k = {p['k_consecutive']}, tau_m = {p['tau_m']}, lam = {p['lam']}",
        f"- Ràng buộc cảnh báo giả/giờ <= {payload['max_false_alerts_per_hour']}: "
        + ("đạt" if payload["feasible"] else "KHÔNG đạt (chọn tổ hợp ít nhất)"),
        "",
        "| Tập | n | macro-F1 | Recall MISSED | Recall DIFFICULTY | Cảnh báo giả/giờ "
        "| NEEDS_REVIEW |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in payload["metrics"].items():
        rt = m["recall_targets"]
        r_missed = rt.get("MISSED", float("nan"))
        r_diff = rt.get("DIFFICULTY_SWALLOWING", float("nan"))
        lines.append(
            f"| {name} | {m['n']} | {m['macro_f1']:.3f} | {r_missed:.3f} | {r_diff:.3f} "
            f"| {m['false_alerts_per_hour']:.2f} | {m['n_needs_review']} |"
        )
    return "\n".join(lines) + "\n"

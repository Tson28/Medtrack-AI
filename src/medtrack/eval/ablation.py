"""Chạy các cấu hình ablation A-F (configs/ablation/*.yaml) trên cùng các phiên và so sánh.

    A  YOLO + luật (FSM)            B  A + MediaPipe          C  B + TCN
    D  C + VLM chọn lọc             E  chỉ VLM trên toàn clip  F  C + GBM khó nuốt (so với luật ở C)

Bỏ một khối = xóa nhóm đặc trưng tương ứng (giá trị 0, mask 0) trước mọi bước sau, đúng như khi
khối đó không chạy. Mỗi cấu hình học decision gate riêng trên VAL (``grid_search``) rồi mới đánh
giá; chỉ đánh giá trên test/hard_test khi ``final_test`` (một lần, sau khi khóa mọi tham số), còn
lại đánh giá trên val (lạc quan vì gate học trên chính val).

Chỉ số mỗi cấu hình: macro-F1 cấp phiên, P/R/F1 từng kết luận, recall MISSED và DIFFICULTY,
cảnh báo giả/giờ, F1 cờ khó nuốt, F1 theo đoạn @IoU (cấu hình có TCN), số lần gọi VLM, chi phí,
thời gian xử lý sau perception. Khoảng tin cậy 95% bằng bootstrap theo người; so sánh cặp bằng
paired bootstrap theo người + McNemar.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import (
    AblationConfig,
    AblationModules,
    AppConfig,
    apply_ablation,
    load_ablation,
)
from medtrack.data.annotations import ClipArrays
from medtrack.data.dataset import LabeledClip, is_synthetic, load_split_clips
from medtrack.eval.bootstrap import CI, mcnemar, paired_bootstrap, subject_bootstrap
from medtrack.eval.metrics import flag_metrics, segmental_f1, session_outcome_metrics
from medtrack.features.spec import GROUP_SLICES, GROUPS, MOUTH_REF_IDX
from medtrack.features.windowing import window_probs_to_frames
from medtrack.fusion.decision_gate import (
    GATE_OUTCOMES,
    OUTCOME_POS,
    DecisionGate,
    vlm_to_distribution,
)
from medtrack.runtime.session import Models, SessionPipeline, load_models
from medtrack.schemas import ACTION_INDEX, NUM_ACTIONS, DifficultyFlag, Outcome, VLMResult
from medtrack.train.fit_fusion import SessionCase, analyze_clips, grid_search
from medtrack.vlm import VLMUnavailableError, build_backend
from medtrack.vlm.base import KeyframeImage, VLMBackend

ALL_CONFIGS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
#: Các cặp so sánh (A, B): B thêm đúng một khối so với A.
PAIRS: tuple[tuple[str, str], ...] = (("A", "B"), ("B", "C"), ("C", "D"), ("C", "F"), ("E", "D"))

CI_METRICS = ("macro_f1", "recall_MISSED", "recall_DIFFICULTY_SWALLOWING", "flag_f1")


def mask_modules(clip: ClipArrays, modules: AblationModules) -> ClipArrays:
    """Bản sao clip với các nhóm đặc trưng của khối bị tắt đặt về 0 (cả mask)."""
    f = np.array(clip.features, copy=True)
    m = np.array(clip.masks, copy=True)
    off = [] if modules.yolo else ["yolo"]
    if not modules.mediapipe:
        off += ["face", "hand", "pose"]
    for g in off:
        f[:, GROUP_SLICES[g]] = 0.0
        m[:, GROUPS.index(g)] = 0.0
    if "face" in off:  # không có mặt -> không có tham chiếu miệng
        f[:, MOUTH_REF_IDX] = 0.0
    return replace(clip, features=f, masks=m)


def _masked(clips: list[LabeledClip], modules: AblationModules) -> list[LabeledClip]:
    return [replace(lc, clip=mask_modules(lc.clip, modules)) for lc in clips]


@dataclass
class ConfigResult:
    """Kết quả một cấu hình."""

    name: str
    description: str
    status: str  # "ok" | "skipped"
    reason: str = ""
    notes: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    ci: dict[str, CI] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    vlm: dict[str, Any] = field(default_factory=dict)


@dataclass
class AblationReport:
    """Mọi kết quả của một lần chạy ablation."""

    configs: list[ConfigResult]
    pairs: list[dict[str, Any]]
    eval_splits: tuple[str, ...]
    synthetic: bool
    final_test: bool
    train_pill_types: set[str]

    def get(self, name: str) -> ConfigResult | None:
        return next((c for c in self.configs if c.name == name), None)


# --------------------------------------------------------------------------- chỉ số


def config_metrics(rows: list[dict[str, Any]], cfg: AppConfig) -> dict[str, Any]:
    """Chỉ số tổng hợp từ bảng dự đoán theo phiên."""
    m = session_outcome_metrics(
        [r["y_true"] for r in rows],
        [r["y_pred"] for r in rows],
        [r["duration_sec"] for r in rows],
        cfg.alerts.alert_outcomes,
        cfg.fusion.objective.recall_targets,
    )
    fl = flag_metrics([r["flags_true"] for r in rows], [r["flags_pred"] for r in rows])
    m["flags"] = fl
    m["flag_f1"] = fl["f1"]
    for t, v in m["recall_targets"].items():
        m[f"recall_{t}"] = v
    m["n_vlm_calls"] = int(sum(r["used_vlm"] for r in rows))
    tms = [r["time_ms"] for r in rows]
    frames = sum(r["n_frames"] for r in rows)
    m["time_ms_per_session"] = float(np.mean(tms)) if tms else 0.0
    m["frames_per_sec_post_perception"] = frames / (sum(tms) / 1000.0) if sum(tms) > 0 else 0.0
    segs = [r["segmental"] for r in rows if r.get("segmental") is not None]
    if segs:
        m["segmental_f1_iou"] = float(np.mean([s["macro_f1"] for s in segs]))
        m["frame_macro_f1"] = float(np.mean([s["frame_macro_f1"] for s in segs]))
    return m


def _metric_fn(
    rows: list[dict[str, Any]], cfg: AppConfig, key: str
) -> Callable[[np.ndarray], float]:
    def fn(idx: np.ndarray) -> float:
        return float(config_metrics([rows[i] for i in idx], cfg)[key])

    return fn


def bootstrap_cis(rows: list[dict[str, Any]], cfg: AppConfig) -> dict[str, CI]:
    """CI 95% theo người cho các chỉ số chính."""
    subj = [r["subject_id"] for r in rows]
    e = cfg.eval
    return {
        k: subject_bootstrap(
            subj, _metric_fn(rows, cfg, k), e.bootstrap_resamples, cfg.project.seed, e.ci_alpha
        )  # fmt: skip
        for k in CI_METRICS
    }


# --------------------------------------------------------------------------- một cấu hình


def _row(
    lc: LabeledClip, split: str, pred: Outcome, flags: list[DifficultyFlag], used_vlm: bool,
    time_ms: float,
) -> dict[str, Any]:  # fmt: skip
    r = lc.record
    return {
        "session_id": r.session_id, "subject_id": r.subject_id, "split": split,
        "scenario": r.scenario or "", "lighting": r.lighting, "camera_angle": r.camera_angle,
        "pill_type": r.pill_type, "accessories": list(r.accessories),
        "y_true": r.outcome, "y_pred": pred, "correct": pred == r.outcome,
        "flags_true": set(r.difficulty_flags), "flags_pred": set(flags), "used_vlm": used_vlm,
        "n_frames": lc.clip.n_frames, "duration_sec": lc.clip.n_frames / lc.clip.fps,
        "time_ms": time_ms, "segmental": None,
    }  # fmt: skip


def _segmental(case: SessionCase, cfg: AppConfig) -> dict[str, float] | None:
    a = case.analysis
    if a.window_probs is None or not len(a.window_probs):
        return None
    w = cfg.windowing
    fp = window_probs_to_frames(
        a.window_probs, a.window_end_frames - w.size_frames + 1, a.n_frames,
        w.size_frames, w.stride_frames, align="center",
    )  # fmt: skip
    pred = fp.argmax(axis=1)
    true = case.clip.labels
    seg = segmental_f1(true, pred, NUM_ACTIONS, cfg.eval.segment_iou, (ACTION_INDEX["idle"],))
    from medtrack.eval.metrics import classification_summary

    frame = classification_summary(true, pred, [str(i) for i in range(NUM_ACTIONS)])
    return {"macro_f1": seg["macro_f1"], "frame_macro_f1": frame["macro_f1"]}


def _run_full_clip_vlm(
    clips: dict[str, list[LabeledClip]], vlm: VLMBackend, cfg: AppConfig
) -> list[dict[str, Any]]:
    """Cấu hình E: VLM nhận các khung cách đều trên toàn clip; không FSM/TCN/GBM."""
    rows = []
    n = cfg.vlm.keyframes.max_frames
    for split, lst in clips.items():
        for lc in lst:
            t0 = time.perf_counter()
            dur = lc.clip.n_frames / lc.clip.fps
            frames = [KeyframeImage(None, f"frame at {dur * (i + 0.5) / n:.1f}s") for i in range(n)]
            res: VLMResult | None = vlm.verify(frames)
            if res is None:
                pred, flags = Outcome.NEEDS_REVIEW, []
            else:
                pred = GATE_OUTCOMES[int(np.argmax(vlm_to_distribution(res)))]
                flags = list(res.difficulty_signs)
            rows.append(_row(lc, split, pred, flags, res is not None,
                             (time.perf_counter() - t0) * 1000.0))  # fmt: skip
    return rows


def run_config(
    ab: AblationConfig,
    splits: dict[str, list[LabeledClip]],
    eval_names: tuple[str, ...],
    base_cfg: AppConfig,
    tcn: str | Path | None,
    gbm: str | Path | None,
    mock_vlm: bool,
    log: Callable[[str], None] = print,
) -> ConfigResult:
    """Chạy một cấu hình: học gate trên val, đánh giá trên ``eval_names``."""
    mod = ab.modules
    res = ConfigResult(ab.name, ab.description, "ok")
    cfg = apply_ablation(base_cfg, ab)
    vlm = None
    if mod.vlm != "off":
        try:
            vlm = build_backend(cfg.vlm, mock=mock_vlm)
        except VLMUnavailableError as exc:
            return replace(res, status="skipped", reason=f"VLM không dùng được: {exc}")
        if vlm is None:
            return replace(res, status="skipped", reason="cần VLM (bật vlm hoặc dùng --mock-vlm)")
        if vlm.name == "mock":
            res.notes.append("VLM GIẢ LẬP: p_vlm không mang thông tin")
    if mod.tcn and tcn is None:
        return replace(res, status="skipped", reason="cần checkpoint TCN (--tcn)")
    if mod.difficulty == "gbm" and gbm is None:
        return replace(res, status="skipped", reason="cần mô hình GBM (--gbm)")
    eval_clips = {s: _masked(splits[s], mod) for s in eval_names if splits[s]}

    if not mod.fsm:  # E
        if mod.vlm != "full_clip":
            return replace(res, status="skipped", reason="không FSM thì phải dùng VLM toàn clip")
        res.rows = _run_full_clip_vlm(eval_clips, vlm, cfg)  # type: ignore[arg-type]
    else:
        models: Models = load_models(
            cfg, tcn=tcn if mod.tcn else None, difficulty=gbm if mod.difficulty == "gbm" else None
        )
        pipe = SessionPipeline(cfg, models, vlm=None)
        src = "tcn" if mod.tcn else "none"
        val = analyze_clips(_masked(splits["val"], mod), pipe, src)
        y = np.array([OUTCOME_POS[c.y] for c in val], dtype=np.int64)
        cache: dict[str, VLMResult | None] = {}
        vpipe = SessionPipeline(cfg, models, vlm) if vlm is not None else None

        def vlm_fn(c: SessionCase) -> VLMResult | None:
            sid = c.clip.session_id
            if sid not in cache:
                cache[sid] = vpipe.call_vlm(pipe.keyframes(c.analysis), None)  # type: ignore[union-attr]
            return cache[sid]

        fn = vlm_fn if vlm is not None else None
        params, stack, _, _, feasible = grid_search(val, y, cfg, fn, log=lambda s: None)
        res.params = {"k": params.k_consecutive, "tau_m": params.tau_m, "lam": params.lam,
                      "feasible_on_val": feasible}  # fmt: skip
        gate = DecisionGate(cfg, stack, params)
        for split, lst in eval_clips.items():
            for lc in lst:
                t0 = time.perf_counter()
                case = analyze_clips([lc], pipe, src)[0]
                prep = gate.prepare(case.analysis.inputs)
                v = fn(case) if (fn is not None and prep.wants_vlm) else None
                d = gate.finalize(prep, v)
                row = _row(lc, split, d.outcome, d.difficulty_flags, d.used_vlm,
                           (time.perf_counter() - t0) * 1000.0)  # fmt: skip
                row["segmental"] = _segmental(case, cfg) if mod.tcn else None
                res.rows.append(row)
    if vlm is not None:
        res.vlm = vlm.stats.summary()
    res.metrics = config_metrics(res.rows, cfg)
    res.ci = bootstrap_cis(res.rows, cfg)
    log(f"{ab.name}: macro-F1 {res.ci['macro_f1'].fmt()}  ({ab.description})")
    return res


# --------------------------------------------------------------------------- toàn bộ


def compare_pairs(results: list[ConfigResult], cfg: AppConfig) -> list[dict[str, Any]]:
    """So sánh cặp trên CÙNG các phiên (paired bootstrap theo người + McNemar)."""
    by = {r.name: r for r in results if r.status == "ok"}
    out = []
    for a, b in PAIRS:
        if a not in by or b not in by:
            continue
        ra = {r["session_id"]: r for r in by[a].rows}
        rb = {r["session_id"]: r for r in by[b].rows}
        ids = sorted(set(ra) & set(rb))
        rows_a = [ra[i] for i in ids]
        rows_b = [rb[i] for i in ids]
        subj = [ra[i]["subject_id"] for i in ids]
        e = cfg.eval
        pb = paired_bootstrap(
            subj, _metric_fn(rows_a, cfg, "macro_f1"), _metric_fn(rows_b, cfg, "macro_f1"),
            e.bootstrap_resamples, cfg.project.seed, e.ci_alpha,
        )  # fmt: skip
        mc = mcnemar([r["correct"] for r in rows_a], [r["correct"] for r in rows_b])
        out.append({"a": a, "b": b, "n": len(ids), "diff_macro_f1": pb.diff,
                    "p_bootstrap": pb.p_value, "mcnemar": mc})  # fmt: skip
    return out


def run_ablation(
    data_dir: str | Path,
    cfg: AppConfig,
    names: tuple[str, ...] = ALL_CONFIGS,
    tcn: str | Path | None = None,
    gbm: str | Path | None = None,
    mock_vlm: bool = False,
    final_test: bool = False,
    config_dir: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> AblationReport:
    """Chạy các cấu hình ``names`` và so sánh cặp."""
    splits = load_split_clips(data_dir, cfg)
    if not splits["val"]:
        raise ValueError("Cần tập val để học decision gate")
    eval_names = ("test", "hard_test") if final_test else ("val",)
    if not any(splits[s] for s in eval_names):
        raise ValueError(f"Không có phiên nào ở {eval_names}")
    results = []
    for n in names:
        ab = load_ablation(n, config_dir)
        r = run_config(ab, splits, eval_names, cfg, tcn, gbm, mock_vlm, log)
        if r.status != "ok":
            log(f"{n}: BỎ QUA ({r.reason})")
        results.append(r)
    train_pills = {lc.record.pill_type for lc in splits["train"]}
    return AblationReport(
        configs=results,
        pairs=compare_pairs(results, cfg),
        eval_splits=eval_names,
        synthetic=is_synthetic(data_dir),
        final_test=final_test,
        train_pill_types=train_pills,
    )


def summary_rows(rep: AblationReport) -> list[dict[str, Any]]:
    """Một dòng mỗi cấu hình cho bảng kết quả."""
    rows = []
    for r in rep.configs:
        if r.status != "ok":
            rows.append({"config": r.name, "status": f"bỏ qua: {r.reason}"})
            continue
        m = r.metrics
        rows.append({
            "config": r.name,
            "status": "ok" + (" (" + "; ".join(r.notes) + ")" if r.notes else ""),
            "n": m["n"],
            "macro_f1": r.ci["macro_f1"].fmt(),
            "recall_MISSED": r.ci["recall_MISSED"].fmt(),
            "recall_DIFFICULTY": r.ci["recall_DIFFICULTY_SWALLOWING"].fmt(),
            "flag_f1": r.ci["flag_f1"].fmt(),
            "false_alerts_per_hour": f"{m['false_alerts_per_hour']:.2f}",
            "needs_review": m["n_needs_review"],
            "segmental_f1": f"{m['segmental_f1_iou']:.3f}" if "segmental_f1_iou" in m else "-",
            "vlm_calls": m["n_vlm_calls"],
            "ms_per_session": f"{m['time_ms_per_session']:.1f}",
        })  # fmt: skip
    return rows

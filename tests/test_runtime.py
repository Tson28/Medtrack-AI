"""Đầu-cuối: S1-S8 trên dữ liệu tổng hợp, MISSED do lịch, offline, thời gian thực, lệnh run/fit-fusion.

Mọi kết quả ở đây là trên dữ liệu TỔNG HỢP: chỉ chứng minh đường ống chạy đúng logic.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from typer.testing import CliRunner

from medtrack.cli import app
from medtrack.config import AppConfig, DoseWindow, ScheduleConfig
from medtrack.data.dataset import load_split_clips
from medtrack.events.emitter import EventEmitter
from medtrack.fusion.decision_gate import GateParams
from medtrack.runtime.offline import run_offline
from medtrack.runtime.realtime import RealtimeRunner
from medtrack.runtime.session import Models, SessionPipeline, load_fusion_params, load_models
from medtrack.schedule.scheduler import DoseScheduler
from medtrack.schemas import DifficultyFlag, Outcome, SessionEvent
from medtrack.train.extract_keypoints import build_backends
from medtrack.train.fit_fusion import analyze_clips, fit_fusion
from medtrack.vlm.mock_backend import MockBackend

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
runner = CliRunner()


@pytest.fixture(scope="module")
def trained(cfg: AppConfig, synthetic_root, tmp_path_factory) -> dict[str, Path]:
    """Mô hình khó nuốt (GBM) + fusion học trên dữ liệu tổng hợp với hành động từ nhãn thật."""
    pytest.importorskip("sklearn")
    from medtrack.train.train_session import train_session

    out = tmp_path_factory.mktemp("trained")
    train_session(synthetic_root, out / "s", cfg, models=("gbm",), log=lambda s: None)
    gbm = out / "s" / "models" / "gbm.pkl"
    models = load_models(cfg, difficulty=gbm)
    fit_fusion(synthetic_root, out / "f", cfg, models, action_source="labels", log=lambda s: None)
    return {"gbm": gbm, "fusion": out / "f" / "fusion_params.json"}


# --------------------------------------------------------------------------- S1-S8


EXPECTED = {
    "S1": (Outcome.TAKEN, set()),
    "S2": (Outcome.MISSED, set()),
    "S3": (Outcome.SUSPECTED_NOT_SWALLOWED, set()),
    "S4": (Outcome.TAKEN, {DifficultyFlag.MULTIPLE_SIPS, DifficultyFlag.LONG_DURATION}),
    "S5": (
        Outcome.DIFFICULTY_SWALLOWING,
        {DifficultyFlag.MULTIPLE_SIPS, DifficultyFlag.COUGH, DifficultyFlag.RETRY},
    ),
    "S6": (Outcome.SUSPECTED_NOT_SWALLOWED, {DifficultyFlag.SPIT_OUT}),
    "S7": (Outcome.TAKEN, {DifficultyFlag.CHEWING}),
    "S8": (Outcome.TAKEN, set()),
}


@pytest.fixture(scope="module")
def scenario_results(cfg: AppConfig, synthetic_root, trained) -> dict[str, list]:
    """Chạy cả đường ống (FSM + GBM + gate đã fit) trên MỌI phiên, hành động = nhãn thật."""
    models = load_models(cfg, difficulty=trained["gbm"], fusion=trained["fusion"])
    pipe = SessionPipeline(cfg, models)
    out: dict[str, list] = {s: [] for s in EXPECTED}
    for clips in load_split_clips(synthetic_root, cfg).values():
        for case in analyze_clips(clips, pipe, "labels"):
            d = pipe.decide(case.analysis).decision
            out[case.clip.record.scenario].append((case.clip.record, d))
    return out


@pytest.mark.parametrize("scenario", sorted(EXPECTED))
def test_end_to_end_scenario(scenario: str, scenario_results) -> None:
    """Nhãn phiên đúng cho mọi người; cờ khó nuốt chứa đủ cờ thật và khớp hoàn toàn >= 90%."""
    want_outcome, want_flags = EXPECTED[scenario]
    rows = scenario_results[scenario]
    assert len(rows) == 10
    for rec, d in rows:
        assert rec.outcome == want_outcome  # kiểm tra định nghĩa kịch bản không đổi
        assert d.outcome == want_outcome, (rec.session_id, d.reason)
        assert want_flags <= set(d.difficulty_flags), (rec.session_id, d.difficulty_flags)
        assert DifficultyFlag.GRIMACE not in d.difficulty_flags  # chỉ VLM gán được
    exact = sum(set(d.difficulty_flags) == want_flags for _, d in rows)
    assert exact >= 9, [(r.session_id, d.difficulty_flags) for r, d in rows]


def test_end_to_end_with_trained_tcn(cfg: AppConfig, synthetic_root, trained, tmp_path) -> None:
    """Với TCN thật (nhỏ, huấn luyện nhanh) thay cho nhãn: đa số phiên test vẫn đúng."""
    pytest.importorskip("torch")
    from medtrack.train.train_tcn import train_tcn

    small = cfg.model_copy(deep=True)
    small.tcn = small.tcn.model_copy(update={"channels": 32, "norm_groups": 8})
    tr = train_tcn(synthetic_root, tmp_path / "t", small, max_epochs=25, log=lambda s: None)
    models = load_models(small, tcn=tr.checkpoint, difficulty=trained["gbm"])
    pipe = SessionPipeline(small, models)
    clips = load_split_clips(synthetic_root, small)
    cases = analyze_clips(clips["test"] + clips["hard_test"], pipe, "tcn")
    ok = sum(pipe.decide(c.analysis).decision.outcome == c.y for c in cases)
    assert ok / len(cases) >= 0.8, f"{ok}/{len(cases)}"


# --------------------------------------------------------------------------- fit_fusion


def test_fit_fusion_outputs(cfg: AppConfig, trained) -> None:
    out = trained["fusion"].parent
    for name in ("fusion_params.json", "grid.csv", "metrics.json", "report.md", "run_info.json"):
        assert (out / name).is_file(), name
    stack, params = load_fusion_params(trained["fusion"])
    assert stack.fitted and params.k_consecutive in cfg.fusion.grid.k_consecutive
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["synthetic_data"] and m["in_sample_warning"] and "test" not in m["metrics"]
    assert m["vlm"] is None and params.tau_m == cfg.fusion.tau_m  # không VLM: giữ tau_m


def test_fit_fusion_with_mock_vlm_searches_tau_lam(cfg: AppConfig, synthetic_root, trained,
                                                   tmp_path) -> None:  # fmt: skip
    models = load_models(cfg, difficulty=trained["gbm"])
    vlm = MockBackend(cfg.vlm)
    p = fit_fusion(synthetic_root, tmp_path, cfg, models, vlm=vlm, action_source="labels",
                   final_test=True, log=lambda s: None)  # fmt: skip
    rows = (tmp_path / "grid.csv").read_text(encoding="utf-8").splitlines()
    g = cfg.fusion.grid
    assert len(rows) - 1 == len(g.k_consecutive) * len(g.tau_m) * len(g.lam)
    assert {"val", "test", "hard_test"} <= set(p["metrics"])
    assert vlm.stats.summary()["calls"] > 0


# --------------------------------------------------------------------------- offline + CLI


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    cv2 = pytest.importorskip("cv2")
    p = tmp_path_factory.mktemp("vid") / "clip.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(30 * 15):
        w.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    w.release()
    return p


def test_offline_with_forced_mock_vlm(cfg: AppConfig, video: Path, tmp_path) -> None:
    det, mp = build_backends(cfg, "mock", "mock")
    vlm = MockBackend(cfg.vlm)
    models = Models(params=GateParams(tau_m=1.0, lam=0.6, k_consecutive=1))  # luôn gọi VLM
    pipe = SessionPipeline(cfg, models, vlm)
    res = run_offline(video, cfg, pipe, det, mp, EventEmitter(tmp_path / "ev"),
                      annotate=tmp_path / "ann.mp4")  # fmt: skip
    ev = SessionEvent.model_validate_json(res.event_path.read_text(encoding="utf-8"))
    assert ev.used_vlm and "low_margin" in res.output.decision.triggers
    assert vlm.last_n_images == len(res.output.keyframes) >= cfg.vlm.keyframes.min_frames
    assert ev.model_versions["vlm"].startswith("mock") and ev.model_versions["stacking"]
    assert res.annotated is not None and res.annotated.stat().st_size > 0


def test_cli_run_acceptance(video: Path, tmp_path) -> None:
    """Nghiệm thu: medtrack run --source video.mp4 --mock-vlm xuất Event JSON hợp lệ."""
    out = tmp_path / "events"
    r = runner.invoke(
        app, ["run", "--source", str(video), "--mock-vlm", "--mock", "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    files = list(out.glob("*.json"))
    assert len(files) == 1
    ev = SessionEvent.model_validate_json(files[0].read_text(encoding="utf-8"))
    assert ev.outcome in set(Outcome) and abs(sum(ev.probabilities.values()) - 1) < 1e-3
    assert "GIẢ LẬP" in r.output and "Event JSON" in r.output


def test_cli_run_with_all_models(video: Path, trained, tmp_path) -> None:
    out = tmp_path / "events"
    r = runner.invoke(app, ["run", "--source", str(video), "--mock-vlm", "--mock", "--out", str(out),
                            "--difficulty", str(trained["gbm"]), "--fusion", str(trained["fusion"])])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "KHỞI TẠO" not in r.output  # đã có fusion_params


def test_cli_run_errors(video: Path, tmp_path) -> None:
    r = runner.invoke(app, ["run", "--source", str(tmp_path / "nope.mp4"), "--mock"])
    assert r.exit_code == 2
    r = runner.invoke(
        app, ["run", "--source", str(video), "--mock", "--fusion", str(tmp_path / "x")]
    )
    assert r.exit_code == 2


def test_cli_fit_fusion(synthetic_root, trained, tmp_path) -> None:
    r = runner.invoke(app, ["fit-fusion", str(synthetic_root), "--difficulty", str(trained["gbm"]),
                            "--action-source", "labels", "--out", str(tmp_path)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "DỮ LIỆU TỔNG HỢP" in r.output and (tmp_path / "fusion_params.json").is_file()
    r = runner.invoke(app, ["fit-fusion", str(synthetic_root), "--out", str(tmp_path / "b")])
    assert r.exit_code == 2  # action_source=tcn nhưng không có --tcn


# --------------------------------------------------------------------------- thời gian thực


class ListSource:
    """Nguồn khung giả: n khung ảnh đen."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.i = 0
        self.released = False

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.zeros((120, 160, 3), np.uint8)

    def release(self) -> None:
        self.released = True


def rt_runner(cfg: AppConfig, tmp_path: Path, vlm=None, scheduler=None, start=None, mock=True,
              params: GateParams | None = None) -> RealtimeRunner:  # fmt: skip
    det, mp = build_backends(cfg, "mock", "mock") if mock else (None, None)
    pipe = SessionPipeline(cfg, Models(params=params), vlm)
    return RealtimeRunner(cfg, pipe, det, mp, EventEmitter(tmp_path / "ev"), None, scheduler,
                          start_time=start or datetime(2026, 12, 11, 9, 0, tzinfo=TZ),
                          source_time=True)  # fmt: skip


def test_realtime_emits_sessions(cfg: AppConfig, tmp_path) -> None:
    src = ListSource(30 * 40)  # 40 s, cảnh giả lặp chu kỳ 14 s
    st = rt_runner(cfg, tmp_path).run(src, native_fps=30.0)
    assert src.released and st.frames_processed == 20 * 40
    assert st.sessions >= 1 and st.events and st.fps > 0
    assert {s.name for s in st.stage_stats} >= {"yolo", "mediapipe", "features", "fsm", "total"}
    for ev in st.events:
        SessionEvent.model_validate(ev.model_dump())


def test_realtime_vlm_does_not_block(cfg: AppConfig, tmp_path) -> None:
    """VLM chậm (0,4 s) chạy ở luồng riêng: vòng lặp chính vẫn xử lý khung trong lúc chờ."""
    progress: list[tuple[int, int]] = []
    holder: dict[str, RealtimeRunner] = {}

    class SlowMock(MockBackend):
        def _complete(self, images, system, prompt):
            before = holder["r"].stats.frames_processed
            time.sleep(0.4)
            progress.append((before, holder["r"].stats.frames_processed))
            return super()._complete(images, system, prompt)

    c = cfg.model_copy(deep=True)
    c.runtime.max_session_sec = 15.0  # cảnh giả lặp vô hạn: ép kết thúc phiên giữa luồng
    vlm = SlowMock(c.vlm)
    r = rt_runner(c, tmp_path, vlm=vlm, params=GateParams(1.0, 0.6, 1))
    holder["r"] = r
    src = ListSource(30 * 60)

    def slow_read(orig=src.read):
        time.sleep(0.0005)
        return orig()

    src.read = slow_read  # type: ignore[method-assign]
    st = r.run(src, native_fps=30.0)
    assert progress, "VLM chưa được gọi"
    assert any(after > before for before, after in progress)  # khung vẫn được xử lý khi VLM chạy
    assert any(ev.used_vlm for ev in st.events)
    assert st.vlm["calls"] >= 1


def test_realtime_ctrl_c_finishes_session(cfg: AppConfig, tmp_path) -> None:
    r = rt_runner(cfg, tmp_path)
    orig = r._process
    count = {"n": 0}

    def boom(idx, t, frame):
        count["n"] += 1
        if count["n"] > 150:  # giữa phiên (7,5 s vào cảnh 14 s)
            raise KeyboardInterrupt
        orig(idx, t, frame)

    r._process = boom  # type: ignore[method-assign]
    src = ListSource(30 * 60)
    st = r.run(src, native_fps=30.0)
    assert src.released and len(st.events) == 1  # phiên dở được kết luận như hết clip
    assert st.frames_processed == 150


def test_realtime_scheduler_missed(cfg: AppConfig, tmp_path) -> None:
    """Không có ai uống thuốc (không có perception: FSM luôn IDLE) -> MISSED khi hết cửa sổ."""
    c = cfg.model_copy(deep=True)
    c.schedule = ScheduleConfig(windows=[DoseWindow(name="sang", time="08:00", tolerance_min=30)])
    start = datetime(2026, 12, 11, 8, 29, 50, tzinfo=TZ)
    sched = DoseScheduler(c.schedule, start)
    st = rt_runner(c, tmp_path, scheduler=sched, start=start, mock=False).run(
        ListSource(30 * 20), native_fps=30.0
    )
    missed = [e for e in st.events if e.outcome == Outcome.MISSED]
    assert len(missed) == 1 and missed[0].session_id == "2026-12-11_sang_missed"
    assert missed[0].evidence[0].kind == "schedule"
    assert (tmp_path / "ev" / "2026-12-11_sang_missed.json").is_file()


def test_realtime_session_in_window_prevents_missed(cfg: AppConfig, tmp_path) -> None:
    c = cfg.model_copy(deep=True)
    c.schedule = ScheduleConfig(windows=[DoseWindow(name="sang", time="08:00", tolerance_min=1)])
    start = datetime(2026, 12, 11, 7, 59, 30, tzinfo=TZ)  # phiên bắt đầu trong 07:59-08:01
    sched = DoseScheduler(c.schedule, start)
    st = rt_runner(c, tmp_path, scheduler=sched, start=start).run(ListSource(30 * 20),
                                                                  native_fps=30.0)  # fmt: skip
    assert sched.slots_around(start)[1].started
    assert not any(e.session_id.endswith("_missed") for e in st.events)


def test_reader_drops_oldest_and_never_blocks(cfg: AppConfig, tmp_path) -> None:
    """Camera (không có FPS tệp): hàng đợi đầy thì bỏ khung CŨ NHẤT, không bao giờ treo."""
    import queue

    r = rt_runner(cfg, tmp_path)
    q: queue.Queue = queue.Queue(maxsize=2)
    src = ListSource(10)

    def slow_read(orig=src.read):
        time.sleep(0.06)  # > 1/20 s: mọi khung đều được lấy mẫu
        return orig()

    src.read = slow_read  # type: ignore[method-assign]
    t = threading.Thread(target=r._reader, args=(src, q, None, None))
    t.start()
    t.join(timeout=5)
    assert not t.is_alive()  # không treo dù không ai đọc hàng đợi
    assert r.stats.frames_dropped >= 1 and r.stats.frames_read == 10


def test_realtime_time_is_monotonic_from_start(cfg: AppConfig, tmp_path) -> None:
    r = rt_runner(cfg, tmp_path)
    assert r._now(2.0) - r.start_time == timedelta(seconds=2)

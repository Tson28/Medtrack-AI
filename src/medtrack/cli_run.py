"""Lệnh GĐ 5: ``medtrack run`` (offline / thời gian thực) và ``medtrack fit-fusion``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from medtrack.config import AppConfig, load_config

ConfigDirOpt = Annotated[
    Path | None, typer.Option(help="Thư mục chứa default.yaml, fsm.yaml, fusion.yaml.")
]


def _models(cfg: AppConfig, tcn: Path | None, difficulty: Path | None, fusion: Path | None):
    from medtrack.runtime.session import load_models

    for p in (tcn, difficulty, fusion):
        if p is not None and not p.is_file():
            typer.echo(f"Không tìm thấy tệp: {p}", err=True)
            raise typer.Exit(code=2)
    if tcn is not None:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            typer.echo("--tcn cần torch: pip install -e '.[ml]'", err=True)
            raise typer.Exit(code=2)
    return load_models(cfg, tcn, difficulty, fusion)


def run_cmd(
    source: Annotated[str, typer.Option("--source", help="Tệp video, hoặc số camera (vd 0).")],
    mock_vlm: Annotated[
        bool, typer.Option("--mock-vlm", help="Bật VLM GIẢ LẬP (không gọi mạng, không cần khóa).")
    ] = False,
    mock: Annotated[
        bool, typer.Option("--mock", help="Detector + MediaPipe GIẢ LẬP (không cần model).")
    ] = False,
    detector: Annotated[str, typer.Option(help="yolo | mock | none")] = "yolo",
    mediapipe: Annotated[str, typer.Option(help="real | mock | none")] = "real",
    tcn: Annotated[Path | None, typer.Option(help="best.pt của train-tcn.")] = None,
    difficulty: Annotated[
        Path | None, typer.Option(help="models/<tên>.pkl của train-session.")
    ] = None,
    fusion: Annotated[Path | None, typer.Option(help="fusion_params.json của fit-fusion.")] = None,
    out: Annotated[
        Path | None, typer.Option(help="Thư mục Event JSON (mặc định events.output_dir).")
    ] = None,
    annotate: Annotated[
        Path | None, typer.Option(help="Ghi video chú thích (chỉ chế độ tệp).")
    ] = None,
    realtime: Annotated[
        bool, typer.Option("--realtime", help="Xử lý tệp bằng vòng lặp thời gian thực.")
    ] = False,
    schedule: Annotated[
        bool,
        typer.Option("--schedule/--no-schedule", help="Theo dõi lịch uống thuốc (thời gian thực)."),
    ] = True,
    max_frames: Annotated[int | None, typer.Option(help="Dừng sau N khung lấy mẫu.")] = None,
    session_id: Annotated[str | None, typer.Option(help="Mã phiên (chế độ tệp).")] = None,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Chạy đường ống đầy đủ -> Event JSON (+ cảnh báo). Tệp: một phiên; camera: thời gian thực."""
    from medtrack.alerts import AlertDispatcher, build_sinks
    from medtrack.events.emitter import EventEmitter
    from medtrack.io.video import VideoError
    from medtrack.perception.mp_extractor import ModelFileMissingError
    from medtrack.runtime.session import SessionPipeline
    from medtrack.train.extract_keypoints import build_backends
    from medtrack.vlm import VLMUnavailableError, build_backend

    cfg = load_config(config_dir)
    if mock:
        detector, mediapipe = "mock", "mock"
    is_cam = source.isdigit()
    if not is_cam and not Path(source).is_file():
        typer.echo(f"Không tìm thấy video: {source}", err=True)
        raise typer.Exit(code=2)
    models = _models(cfg, tcn, difficulty, fusion)
    try:
        vlm = build_backend(cfg.vlm, mock=mock_vlm)
        det, mp = build_backends(cfg, detector, mediapipe)
        sinks = build_sinks(cfg.alerts)
    except (VLMUnavailableError, ModelFileMissingError, ValueError, RuntimeError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        if isinstance(exc, ModelFileMissingError):
            typer.echo("Gợi ý: thêm --mock để chạy thử bằng perception giả lập.", err=True)
        raise typer.Exit(code=2) from exc
    pipeline = SessionPipeline(cfg, models, vlm)
    emitter = EventEmitter(out or cfg.events.output_dir)
    alerts = AlertDispatcher(cfg.alerts, sinks)

    notes = []
    if "mock" in (detector, mediapipe):
        notes.append("perception GIẢ LẬP: kết quả không phản ánh nội dung video")
    if vlm is not None and vlm.name == "mock":
        notes.append("VLM GIẢ LẬP: p_vlm không mang thông tin")
    if models.tcn is None:
        notes.append("không có TCN: FSM chỉ dùng bằng chứng hình học")
    if not pipeline.gate.stacking.fitted:
        notes.append("decision gate dùng trọng số KHỞI TẠO (chưa fit-fusion)")
    for n in notes:
        typer.echo(f"LƯU Ý: {n}")

    if is_cam or realtime:
        _run_realtime(cfg, source, pipeline, det, mp, emitter, alerts, schedule, max_frames)
        return
    from medtrack.runtime.offline import run_offline

    try:
        res = run_offline(
            source, cfg, pipeline, det, mp, emitter, alerts,
            session_id=session_id, annotate=annotate, max_frames=max_frames,
        )  # fmt: skip
    except (VideoError, ValueError, RuntimeError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    ev = res.output.event
    assert ev is not None
    d = res.output.decision
    typer.echo(ev.describe())
    typer.echo(
        f"FSM: {res.output.analysis.fsm.outcome.value} ({res.output.analysis.fsm.reason}); "
        f"p_sess={res.output.analysis.p_sess:.2f}; margin={d.margin:.2f}"
    )
    typer.echo(
        "VLM: " + ("đã gọi" if d.used_vlm else "không gọi")
        + (f" (lý do: {', '.join(d.triggers)})" if d.triggers else "")
    )  # fmt: skip
    if vlm is not None:
        s = vlm.stats.summary()
        cost = s["cost_usd"]
        no_price = cfg.vlm.price_per_mtok_input is None or cfg.vlm.price_per_mtok_output is None
        cost_txt = (
            "chưa điền giá trong cấu hình" if (cost is None or no_price) else f"{cost:.4f} USD"
        )
        typer.echo(
            f"Thống kê VLM: {s['calls']} lần gọi, {s['attempts']} lần thử, "
            f"độ trễ TB {s['latency_ms_mean'] or 0:.0f} ms, chi phí ước tính: {cost_txt}"
        )
    typer.echo(f"{res.extraction.n_frames} khung, FPS trung bình {res.extraction.avg_fps:.1f}")
    typer.echo(f"Event JSON: {res.event_path}")
    if res.annotated:
        typer.echo(f"Video chú thích: {res.annotated}")


def _run_realtime(cfg, source, pipeline, det, mp, emitter, alerts, schedule, max_frames) -> None:  # noqa: ANN001
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from medtrack.runtime.realtime import RealtimeRunner, open_source
    from medtrack.schedule.scheduler import DoseScheduler

    try:
        src, native_fps = open_source(source)
    except RuntimeError as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    now = datetime.now(ZoneInfo(cfg.schedule.timezone))
    sched = DoseScheduler(cfg.schedule, now) if schedule else None
    runner = RealtimeRunner(
        cfg, pipeline, det, mp, emitter, alerts, sched, start_time=now,
        source_time=native_fps is not None,
    )  # fmt: skip
    typer.echo("Đang chạy thời gian thực; Ctrl+C để dừng.")
    st = runner.run(
        src, native_fps=native_fps, max_frames=max_frames,
        on_progress=lambda s: typer.echo(f"  {s.frames_processed} khung, bỏ {s.frames_dropped}"),
    )  # fmt: skip
    typer.echo(f"Đã xử lý {st.frames_processed} khung ({st.fps:.1f} FPS), bỏ {st.frames_dropped}")
    for s in st.stage_stats:
        typer.echo(f"  {s.name:10s} mean {s.mean_ms:7.2f} ms  p95 {s.p95_ms:7.2f} ms")
    for ev in st.events:
        typer.echo(f"  {ev.describe()}")
    typer.echo(f"{len(st.events)} sự kiện -> {emitter.dir}")
    typer.echo(f"Cảnh báo: gửi {st.alerts_sent}, bị giới hạn {st.alerts_suppressed}")
    if st.vlm:
        typer.echo(f"VLM: {st.vlm}")


def fit_fusion_cmd(
    data_dir: Annotated[
        Path, typer.Argument(help="Thư mục dữ liệu (clips/, sessions.json, splits.json).")
    ],
    tcn: Annotated[Path | None, typer.Option(help="best.pt của train-tcn.")] = None,
    difficulty: Annotated[
        Path | None, typer.Option(help="models/<tên>.pkl của train-session.")
    ] = None,
    action_source: Annotated[
        str, typer.Option(help="tcn | labels (nhãn thật, lạc quan) | none (chỉ FSM hình học)")
    ] = "tcn",
    mock_vlm: Annotated[
        bool, typer.Option("--mock-vlm", help="Dùng VLM GIẢ LẬP khi chọn tham số.")
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Thư mục kết quả.")] = None,
    run_name: Annotated[str, typer.Option(help="Tên lần chạy.")] = "fusion",
    final_test: Annotated[
        bool,
        typer.Option("--final-test", help="Đánh giá thêm test/hard_test (một lần, sau khi khóa)."),
    ] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Học Wf và chọn tau_m, lam, k trên validation; ghi fusion_params.json."""
    from medtrack.train.fit_fusion import IN_SAMPLE_WARNING, fit_fusion
    from medtrack.train.train_tcn import SYNTHETIC_WARNING
    from medtrack.vlm import build_backend

    cfg = load_config(config_dir)
    models = _models(cfg, tcn, difficulty, None)
    out = out or Path(cfg.project.results_dir) / "fusion" / run_name
    try:
        payload = fit_fusion(
            data_dir, out, cfg, models, vlm=build_backend(cfg.vlm, mock=mock_vlm),
            action_source=action_source, final_test=final_test, log=typer.echo,
        )  # fmt: skip
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if payload["synthetic_data"]:
        typer.echo(f"CẢNH BÁO: {SYNTHETIC_WARNING}")
    typer.echo(f"LƯU Ý: {IN_SAMPLE_WARNING}")
    for name, m in payload["metrics"].items():
        typer.echo(
            f"{name}: macro-F1={m['macro_f1']:.3f}, recall MISSED="
            f"{m['recall_targets'].get('MISSED', 0):.3f}, recall DIFFICULTY="
            f"{m['recall_targets'].get('DIFFICULTY_SWALLOWING', 0):.3f}, "
            f"cảnh báo giả/giờ={m['false_alerts_per_hour']:.2f}"
        )
    typer.echo(f"Tham số: {out / 'fusion_params.json'}; báo cáo: {out / 'report.md'}")


def ablation_cmd(
    data_dir: Annotated[
        Path, typer.Argument(help="Thư mục dữ liệu (clips/, sessions.json, splits.json).")
    ],
    tcn: Annotated[Path | None, typer.Option(help="best.pt của train-tcn (cho C, D, F).")] = None,
    gbm: Annotated[
        Path | None, typer.Option(help="models/gbm.pkl của train-session (cho F).")
    ] = None,
    configs: Annotated[str, typer.Option(help="Danh sách cấu hình, vd A,B,C.")] = "A,B,C,D,E,F",
    mock_vlm: Annotated[bool, typer.Option("--mock-vlm", help="VLM GIẢ LẬP cho D và E.")] = False,
    final_test: Annotated[
        bool,
        typer.Option(
            "--final-test", help="Đánh giá trên test + hard_test (một lần, sau khi khóa)."
        ),
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Thư mục kết quả.")] = None,
    run_name: Annotated[str, typer.Option(help="Tên lần chạy.")] = "ablation",
    resamples: Annotated[
        int | None, typer.Option(help="Số lần bootstrap (mặc định theo config).")
    ] = None,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Chạy ablation A-F + độ bền; bảng Markdown/CSV với CI 95% (bootstrap theo người)."""
    from medtrack.eval.ablation import ALL_CONFIGS, run_ablation
    from medtrack.eval.report import write_report

    cfg = load_config(config_dir)
    if resamples is not None:
        cfg.eval.bootstrap_resamples = resamples
    names = tuple(c.strip().upper() for c in configs.split(",") if c.strip())
    bad = [n for n in names if n not in ALL_CONFIGS]
    if bad:
        typer.echo(f"Cấu hình không hợp lệ: {bad}", err=True)
        raise typer.Exit(code=2)
    for p in (tcn, gbm):
        if p is not None and not p.is_file():
            typer.echo(f"Không tìm thấy tệp: {p}", err=True)
            raise typer.Exit(code=2)
    out = out or Path(cfg.project.results_dir) / "ablation" / run_name
    try:
        rep = run_ablation(data_dir, cfg, names, tcn, gbm, mock_vlm, final_test, config_dir,
                           log=typer.echo)  # fmt: skip
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    path = write_report(rep, out, cfg)
    if rep.synthetic:
        from medtrack.train.train_tcn import SYNTHETIC_WARNING

        typer.echo(f"CẢNH BÁO: {SYNTHETIC_WARNING}")
    typer.echo(f"Bảng kết quả: {path}")


def export_onnx_cmd(
    tcn: Annotated[Path | None, typer.Option(help="best.pt của train-tcn.")] = None,
    yolo: Annotated[Path | None, typer.Option(help="Trọng số YOLO (.pt), vd yolo26n.pt.")] = None,
    imgsz: Annotated[int, typer.Option(help="Kích thước ảnh khi xuất YOLO.")] = 640,
    out: Annotated[Path, typer.Option(help="Thư mục kết quả.")] = Path("results/onnx"),
) -> None:
    """Xuất TCN / YOLO26 sang ONNX, kiểm tra khớp và đo tốc độ CPU (GPU nếu có)."""
    import importlib.util

    if tcn is None and yolo is None:
        typer.echo("Cần ít nhất --tcn hoặc --yolo", err=True)
        raise typer.Exit(code=2)
    if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("onnx") is None:
        typer.echo("Thiếu onnx/onnxruntime: pip install -e '.[onnx]'", err=True)
        raise typer.Exit(code=2)
    from medtrack.train.export_onnx import export_tcn, export_yolo, write_export_report

    results = []
    if tcn is not None:
        r = export_tcn(tcn, out / "tcn.onnx", log=typer.echo)
        results.append(r)
        typer.echo(f"TCN -> {r['onnx']} (khớp PyTorch: {r['matches']}, chênh lệch tối đa "
                   f"{r['max_abs_diff_vs_torch']:.2e})")  # fmt: skip
    if yolo is not None:
        try:
            r = export_yolo(yolo, imgsz, log=typer.echo)
        except Exception as exc:  # thiếu trọng số / mạng / ultralytics
            typer.echo(f"Xuất YOLO thất bại: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        results.append(r)
        typer.echo(f"YOLO -> {r['onnx']}")
    for r in results:
        for k, v in r["speed_batch1"].items():
            typer.echo(f"  {r['model']:5s} {k:18s} {v['latency_ms_median']:8.2f} ms/lần "
                       f"({v['runs_per_sec']:.0f} lần/s)")  # fmt: skip
    typer.echo(f"Báo cáo: {write_export_report(results, out)} (tốc độ phụ thuộc máy)")


def reproduce_cmd(
    out: Annotated[Path, typer.Option(help="Thư mục kết quả.")] = Path("results/reproduce"),
    seed: Annotated[int | None, typer.Option(help="Seed (mặc định theo config).")] = None,
    subjects: Annotated[
        int | None, typer.Option(help="Số người giả (mặc định theo config).")
    ] = None,
    max_epochs: Annotated[int | None, typer.Option(help="Số epoch TCN tối đa.")] = None,
    no_onnx: Annotated[bool, typer.Option("--no-onnx", help="Bỏ bước xuất ONNX.")] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Một lệnh: dữ liệu tổng hợp -> huấn luyện -> ablation A-F -> báo cáo -> ONNX."""
    import importlib.util

    missing = [m for m in ("torch", "sklearn") if importlib.util.find_spec(m) is None]
    if missing:
        typer.echo(f"Thiếu {missing}: pip install -e '.[ml]'", err=True)
        raise typer.Exit(code=2)
    from medtrack.reproduce import reproduce

    cfg = load_config(config_dir)
    if seed is not None:
        cfg.project.seed = seed
    try:
        summary = reproduce(out, cfg, subjects=subjects, max_epochs=max_epochs,
                            onnx=not no_onnx, config_dir=config_dir, log=typer.echo)  # fmt: skip
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"Xong. Tóm tắt: {summary}")


def register(app: typer.Typer) -> None:
    """Đăng ký các lệnh vào ứng dụng CLI chính."""
    app.command("run")(run_cmd)
    app.command("fit-fusion")(fit_fusion_cmd)
    app.command("ablation")(ablation_cmd)
    app.command("export-onnx")(export_onnx_cmd)
    app.command("reproduce")(reproduce_cmd)

"""CLI của medtrack (typer)."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from medtrack.cli_run import register as register_run
from medtrack.cli_yolo import yolo_app
from medtrack.config import load_config
from medtrack.data.annotations import read_sessions_json
from medtrack.data.splits import build_splits, read_splits, write_splits
from medtrack.data.synthetic import generate_dataset
from medtrack.data.validate import validate_dataset
from medtrack.runinfo import seed_everything, snapshot_run

app = typer.Typer(
    help="medtrack: ước lượng xác suất trạng thái uống thuốc từ video RGB.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigDirOpt = Annotated[
    Path | None,
    typer.Option("--config-dir", help="Thư mục chứa default.yaml, fsm.yaml, fusion.yaml."),
]


app.add_typer(yolo_app, name="yolo")


@app.command("show-config")
def show_config(config_dir: ConfigDirOpt = None) -> None:
    """In cấu hình đã nạp và kiểm tra (default + fsm + fusion)."""
    cfg = load_config(config_dir)
    typer.echo(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True))


@app.command("synthetic")
def synthetic(
    out: Annotated[Path, typer.Argument(help="Thư mục đầu ra.")] = Path("data/synthetic"),
    subjects: Annotated[
        int | None, typer.Option(help="Số người giả (mặc định theo config).")
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Seed (mặc định theo config).")] = None,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Sinh dữ liệu tổng hợp S1-S8, chia theo subject và validate. Thoát mã 1 nếu có lỗi."""
    cfg = load_config(config_dir)
    if seed is not None:
        cfg.project.seed = seed
    seed_everything(cfg.project.seed)

    records = generate_dataset(cfg, out, n_subjects=subjects, seed=cfg.project.seed)
    typer.echo(
        f"Đã sinh {len(records)} phiên của {len({r.subject_id for r in records})} người giả "
        f"-> {out} (dữ liệu TỔNG HỢP, chỉ để kiểm thử pipeline)"
    )

    split = build_splits(cfg.data, records, cfg.project.seed)
    write_splits(out / cfg.data.splits_file, split)
    typer.echo(
        f"Chia theo subject: train={len(split.train)} val={len(split.val)} "
        f"test={len(split.test)} hard_test={len(split.hard_test)} folds={len(split.folds)}"
    )

    snapshot_run(cfg, out / "run", command=f"medtrack synthetic {out}")
    report = validate_dataset(out, cfg)
    typer.echo(report.format())
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("split")
def split_cmd(
    data_dir: Annotated[Path, typer.Argument(help="Thư mục dữ liệu.")],
    seed: Annotated[int | None, typer.Option(help="Seed (mặc định theo config).")] = None,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Chia subject trong sessions.json thành train/val/test/hard_test và ghi splits.json."""
    cfg = load_config(config_dir)
    seed = cfg.project.seed if seed is None else seed
    sessions = read_sessions_json(data_dir / cfg.data.sessions_file)
    result = build_splits(cfg.data, sessions, seed)
    write_splits(data_dir / cfg.data.splits_file, result)
    typer.echo(
        f"train={len(result.train)} val={len(result.val)} test={len(result.test)} "
        f"hard_test={len(result.hard_test)} folds={len(result.folds)}"
    )


@app.command("validate")
def validate_cmd(
    data_dir: Annotated[Path, typer.Argument(help="Thư mục dữ liệu.")],
    config_dir: ConfigDirOpt = None,
) -> None:
    """Kiểm tra bộ dữ liệu. Thoát mã 1 nếu có lỗi."""
    cfg = load_config(config_dir)
    report = validate_dataset(data_dir, cfg)
    typer.echo(report.format())
    if (data_dir / cfg.data.splits_file).is_file():
        read_splits(data_dir / cfg.data.splits_file).assert_disjoint()
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("extract")
def extract_cmd(
    video: Annotated[Path, typer.Option("--video", help="Đường dẫn video đầu vào.")],
    out: Annotated[Path, typer.Option("--out", help="Thư mục đầu ra.")],
    clip_id: Annotated[str | None, typer.Option(help="Tên clip (mặc định theo tên tệp).")] = None,
    mock: Annotated[
        bool, typer.Option("--mock", help="Dùng detector và MediaPipe GIẢ LẬP (không cần model).")
    ] = False,
    detector: Annotated[str, typer.Option(help="yolo | mock | none")] = "yolo",
    mediapipe: Annotated[str, typer.Option(help="real | mock | none")] = "real",
    max_frames: Annotated[int | None, typer.Option(help="Dừng sau N khung lấy mẫu.")] = None,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Trích đặc trưng khung từ một video, lưu .npz và in FPS trung bình + độ trễ từng khối."""
    from medtrack.io.video import VideoError
    from medtrack.perception.mp_extractor import ModelFileMissingError
    from medtrack.train.extract_keypoints import run_extract

    cfg = load_config(config_dir)
    if mock:
        detector, mediapipe = "mock", "mock"
    if not video.is_file():
        typer.echo(f"Không tìm thấy video: {video}", err=True)
        raise typer.Exit(code=2)
    try:
        result, npz = run_extract(
            video, out, cfg, clip_id=clip_id, detector=detector, mediapipe=mediapipe,
            max_frames=max_frames,
        )  # fmt: skip
    except (VideoError, ModelFileMissingError, RuntimeError, ValueError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    v = result.video
    typer.echo(
        f"Video {video.name}: {v.width}x{v.height}, {v.native_fps:.2f} FPS gốc"
        f"{'' if v.fps_declared else ' (GIẢ ĐỊNH, tệp không khai báo)'} "
        f"-> lấy mẫu {result.fps:.2f} FPS"
    )
    typer.echo(f"Backend: yolo={result.backends['yolo']}, mediapipe={result.backends['mediapipe']}")
    if result.is_mock:
        typer.echo(
            "CẢNH BÁO: dữ liệu GIẢ LẬP, không phản ánh nội dung video; "
            "không dùng để huấn luyện/đánh giá."
        )
    typer.echo(f"Đã xử lý {result.n_frames} khung trong {result.wall_sec:.2f} s")
    typer.echo(f"FPS trung bình: {result.avg_fps:.1f}")
    typer.echo("Độ trễ từng khối (bỏ các khung khởi động):")
    typer.echo(_format_stats(result.stage_stats))
    rates = ", ".join(f"{g}={r:.0%}" for g, r in result.mask_rate.items())
    typer.echo(f"Tỉ lệ khung có mask = 1: {rates}")
    typer.echo(f"Đã ghi: {npz}")


def _need_ml(*modules: str) -> None:
    """Thoát mã 2 kèm hướng dẫn nếu thiếu thư viện nhóm ``ml``."""
    import importlib.util

    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        typer.echo(f"Thiếu thư viện {missing}. Cài: pip install -e '.[ml]'", err=True)
        raise typer.Exit(code=2)


@app.command("train-tcn")
def train_tcn_cmd(
    data_dir: Annotated[
        Path, typer.Argument(help="Thư mục dữ liệu (clips/, sessions.json, splits.json).")
    ],
    out: Annotated[
        Path | None, typer.Option(help="Thư mục kết quả (mặc định results/tcn/<run-name>).")
    ] = None,
    run_name: Annotated[str, typer.Option(help="Tên lần chạy.")] = "tcn",
    max_epochs: Annotated[
        int | None, typer.Option(help="Số epoch tối đa (mặc định theo config).")
    ] = None,
    patience: Annotated[
        int | None, typer.Option(help="Early stopping patience (theo macro-F1 val).")
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Seed (mặc định theo config).")] = None,
    final_test: Annotated[
        bool,
        typer.Option(
            "--final-test", help="Đánh giá thêm test/hard_test (chỉ khi đã khóa mọi lựa chọn)."
        ),
    ] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Huấn luyện TCN nhận dạng hành động; early stopping theo macro-F1 validation."""
    _need_ml("torch")
    from medtrack.train.train_tcn import SYNTHETIC_WARNING, train_tcn

    cfg = load_config(config_dir)
    if seed is not None:
        cfg.project.seed = seed
    out = out or Path(cfg.project.results_dir) / "tcn" / run_name
    try:
        res = train_tcn(data_dir, out, cfg, max_epochs=max_epochs, patience=patience,
                        final_test=final_test, log=typer.echo)  # fmt: skip
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo("")
    if res.synthetic:
        typer.echo(f"CẢNH BÁO: {SYNTHETIC_WARNING}")
    for name in ("val", "test", "hard_test"):
        m = res.metrics.get(name)
        if m is not None:
            typer.echo(f"F1 {name}: macro-F1 = {m['macro_f1']:.3f} ({m['n']} cửa sổ)")
            typer.echo("  " + ", ".join(f"{r['name']}={r['f1']:.2f}" for r in m["per_class"]))
    typer.echo(f"Epoch tốt nhất: {res.best_epoch}/{res.epochs_run}; checkpoint: {res.checkpoint}")
    typer.echo(f"Báo cáo: {res.out_dir / 'report.md'}")


@app.command("train-session")
def train_session_cmd(
    data_dir: Annotated[
        Path, typer.Argument(help="Thư mục dữ liệu (clips/, sessions.json, splits.json).")
    ],
    out: Annotated[
        Path | None, typer.Option(help="Thư mục kết quả (mặc định results/session/<run-name>).")
    ] = None,
    run_name: Annotated[str, typer.Option(help="Tên lần chạy.")] = "session",
    model: Annotated[str, typer.Option(help="gbm | logistic | rule | all")] = "all",
    action_source: Annotated[
        str,
        typer.Option(help="labels (nhãn thật, lạc quan) | tcn (dự đoán TCN, cần --tcn-checkpoint)"),
    ] = "labels",
    tcn_checkpoint: Annotated[Path | None, typer.Option(help="best.pt của train-tcn.")] = None,
    seed: Annotated[int | None, typer.Option(help="Seed (mặc định theo config).")] = None,
    final_test: Annotated[
        bool,
        typer.Option(
            "--final-test", help="Đánh giá thêm test/hard_test (chỉ khi đã khóa mọi lựa chọn)."
        ),
    ] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Huấn luyện mô hình khó nuốt cấp phiên (GBM, logistic, luật); đo mức quan trọng."""
    from medtrack.models.difficulty import MODEL_NAMES

    models = MODEL_NAMES if model == "all" else (model,)
    needs = {"gbm": "sklearn", "logistic": "sklearn"}  # lightgbm tùy chọn (dự phòng sklearn)
    _need_ml(
        *{needs[m] for m in models if m in needs}, *(["torch"] if action_source == "tcn" else [])
    )
    from medtrack.train.train_session import ORACLE_WARNING, train_session
    from medtrack.train.train_tcn import SYNTHETIC_WARNING

    cfg = load_config(config_dir)
    if seed is not None:
        cfg.project.seed = seed
    out = out or Path(cfg.project.results_dir) / "session" / run_name
    try:
        res = train_session(
            data_dir, out, cfg, models=models, action_source=action_source,
            tcn_checkpoint=tcn_checkpoint, final_test=final_test, log=typer.echo,
        )  # fmt: skip
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Lỗi: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo("")
    if res.synthetic:
        typer.echo(f"CẢNH BÁO: {SYNTHETIC_WARNING}")
    if res.action_source == "labels":
        typer.echo(f"LƯU Ý: {ORACLE_WARNING}")
    for name, by_split in res.metrics.items():
        for split, m in by_split.items():
            if split != "train":
                typer.echo(
                    f"F1 {name} {split}: {m['f1']:.3f} "
                    f"(P={m['precision']:.3f}, R={m['recall']:.3f}, n={m['n']})"
                )
    typer.echo(
        f"Báo cáo: {res.out_dir / 'report.md'}; mức quan trọng: {res.out_dir / 'importance.csv'}"
    )


def _format_stats(stats: list) -> str:
    rows = [f"  {'khối':<12}{'n':>6}{'mean':>9}{'p50':>9}{'p95':>9}{'max':>9}   (ms)"]
    for s in stats:
        rows.append(
            f"  {s.name:<12}{s.count:>6}{s.mean_ms:>9.2f}{s.p50_ms:>9.2f}"
            f"{s.p95_ms:>9.2f}{s.max_ms:>9.2f}"
        )
    return "\n".join(rows)


register_run(app)

if __name__ == "__main__":
    app()

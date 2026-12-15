"""Nhóm lệnh ``medtrack yolo ...``: dữ liệu CVAT/YOLO, huấn luyện, đánh giá, tiền gán nhãn."""

from pathlib import Path
from typing import Annotated, Any

import typer

from medtrack.config import AppConfig, load_config
from medtrack.eval.detection import (
    MOCK_BANNER,
    DatasetEval,
    NoisyOracleDetector,
    evaluate_dataset,
    names_from_data_yaml,
    write_detection_report,
)

yolo_app = typer.Typer(
    help="Phát hiện vật thể: chuyển CVAT -> YOLO, huấn luyện, đánh giá, tiền gán nhãn.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigDirOpt = Annotated[
    Path | None, typer.Option("--config-dir", help="Thư mục chứa các tệp cấu hình YAML.")
]


def _fail(msg: str, code: int = 2) -> "typer.Exit":
    typer.echo(f"Lỗi: {msg}", err=True)
    return typer.Exit(code=code)


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def _print_eval(ev: DatasetEval) -> None:
    if ev.mock:
        typer.echo(f"CẢNH BÁO: {MOCK_BANNER}")
    typer.echo(f"Tập {ev.split}: {ev.n_images} ảnh, detector = {ev.detector}")
    typer.echo(f"  {'nhóm':<8}{'n_gt':>6}{'mAP50':>8}{'mAP50-95':>10}{'P':>8}{'R':>8}")
    for g, m in ev.groups.items():
        typer.echo(
            f"  {g:<8}{m.n_gt:>6}{_fmt(m.map50):>8}{_fmt(m.map50_95):>10}"
            f"{_fmt(m.precision):>8}{_fmt(m.recall):>8}"
        )
    typer.echo(f"  {'lớp':<14}{'n_gt':>6}{'AP50':>8}{'AP50-95':>9}{'P':>8}{'R':>8}")
    for name, c in ev.groups["all"].per_class.items():
        typer.echo(
            f"  {name:<14}{c.n_gt:>6}{_fmt(c.ap50):>8}{_fmt(c.ap50_95):>9}"
            f"{_fmt(c.precision):>8}{_fmt(c.recall):>8}"
        )


def _eval_cfg(cfg: AppConfig, weights: str | None, imgsz: int | None = None) -> AppConfig:
    c = cfg.model_copy(deep=True)
    d = c.eval.detection
    c.yolo.conf, c.yolo.iou = d.conf_floor, d.nms_iou
    if weights is not None:
        c.yolo.weights = weights
    if imgsz is not None:
        c.yolo.imgsz = imgsz  # type: ignore[assignment]
    return c


@yolo_app.command("make-mini")
def make_mini(
    out: Annotated[Path, typer.Argument(help="Thư mục đầu ra.")] = Path("data/mini_detection"),
    subjects: Annotated[int, typer.Option(help="Số người giả.")] = 6,
    images_per_subject: Annotated[int, typer.Option(help="Số ảnh mỗi người.")] = 3,
    seed: Annotated[int, typer.Option(help="Seed.")] = 0,
    subject_offset: Annotated[int, typer.Option(help="Mã người bắt đầu từ số này.")] = 0,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Sinh dataset mini GIẢ (ảnh vẽ + XML CVAT) để chạy thử đường ống."""
    from medtrack.data.mini_detection import make_mini_dataset

    cfg = load_config(config_dir)
    img, xml, n_boxes = make_mini_dataset(
        out, cfg, subjects, images_per_subject, seed, subject_offset=subject_offset
    )
    typer.echo(f"Đã sinh {subjects * images_per_subject} ảnh GIẢ, {n_boxes} hộp")
    typer.echo(f"  ảnh: {img}\n  nhãn CVAT: {xml}")
    typer.echo("Đây là dữ liệu vẽ để kiểm thử đường ống, không phản ánh hiệu năng thật.")


@yolo_app.command("cvat-to-yolo")
def cvat_to_yolo_cmd(
    xml: Annotated[list[Path], typer.Option("--xml", help="XML 'CVAT for images 1.1' (lặp được).")],
    images: Annotated[Path, typer.Option("--images", help="Thư mục chứa ảnh gốc.")],
    out: Annotated[Path, typer.Option("--out", help="Thư mục dataset YOLO đầu ra.")],
    subject_map: Annotated[Path | None, typer.Option(help="CSV (image, subject_id).")] = None,
    hard_subjects: Annotated[
        str, typer.Option(help="Mã người cho tập hard_test, cách nhau dấu phẩy.")
    ] = "",
    new_subject_split: Annotated[
        str, typer.Option(help="auto | train (người mới ở vòng sau).")
    ] = "auto",
    on_duplicate: Annotated[str, typer.Option(help="error | newest | skip.")] = "error",
    dry_run: Annotated[bool, typer.Option(help="Chỉ kiểm tra, không ghi tệp.")] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Chuyển nhãn CVAT sang YOLO + data.yaml, chia theo người, kiểm tra nhãn. Mã 1 nếu có lỗi."""
    from medtrack.data.cvat_to_yolo import (
        CvatFormatError,
        convert_cvat_to_yolo,
        load_subject_map,
        validate_yolo_dataset,
    )

    cfg = load_config(config_dir)
    try:
        res = convert_cvat_to_yolo(
            xml,
            images,
            out,
            cfg,
            subject_map=load_subject_map(subject_map) if subject_map else None,
            hard_subjects=tuple(s for s in hard_subjects.split(",") if s),
            new_subject_split=new_subject_split,
            on_duplicate=on_duplicate,
            dry_run=dry_run,
        )
    except (CvatFormatError, ValueError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    for w in res.warnings:
        typer.echo(f"[CẢNH BÁO] {w}")
    for e in res.errors[:30]:
        typer.echo(f"[LỖI] {e}")
    if len(res.errors) > 30:
        typer.echo(f"[LỖI] ... và {len(res.errors) - 30} lỗi nữa")
    if not res.ok:
        typer.echo("Chuyển đổi bị hủy: chưa ghi tệp nào.")
        raise typer.Exit(code=1)
    typer.echo(f"{res.n_images} ảnh, {res.n_boxes} hộp ({res.n_background} ảnh nền)")
    for sp, st in res.per_split.items():
        if st["images"]:
            typer.echo(f"  {sp:<10}{st['images']:>5} ảnh {st['boxes']:>6} hộp")
    typer.echo("Hộp theo lớp: " + ", ".join(f"{k}={v}" for k, v in res.class_counts.items()))
    if dry_run:
        typer.echo("(dry-run: chưa ghi tệp)")
        return
    typer.echo(f"Đã ghi {out / 'data.yaml'}")
    rep = validate_yolo_dataset(out, cfg)
    typer.echo(rep.format())
    if not rep.ok:
        raise typer.Exit(code=1)


@yolo_app.command("validate")
def validate_cmd(
    data: Annotated[Path, typer.Argument(help="Thư mục dataset YOLO (chứa data.yaml).")],
    config_dir: ConfigDirOpt = None,
) -> None:
    """Kiểm tra dataset YOLO: nhãn hợp lệ, ảnh đọc được, không rò rỉ giữa các tập."""
    from medtrack.data.cvat_to_yolo import validate_yolo_dataset

    cfg = load_config(config_dir)
    rep = validate_yolo_dataset(data, cfg)
    typer.echo(rep.format())
    for sp, st in rep.stats.get("splits", {}).items():
        typer.echo(
            f"  {sp:<10}{st['images']:>5} ảnh {st['boxes']:>6} hộp  "
            f"small/medium/large = {st['size_counts']['small']}/{st['size_counts']['medium']}/"
            f"{st['size_counts']['large']}"
        )
    if not rep.ok:
        raise typer.Exit(code=1)


@yolo_app.command("train")
def train_cmd(
    data: Annotated[Path, typer.Option("--data", help="Đường dẫn data.yaml.")],
    model_size: Annotated[str | None, typer.Option(help="n | s | m")] = None,
    imgsz: Annotated[int | None, typer.Option(help="640 | 960 | 1280")] = None,
    epochs: Annotated[int | None, typer.Option(help="Số epoch.")] = None,
    batch: Annotated[int | None, typer.Option(help="Batch size.")] = None,
    device: Annotated[str | None, typer.Option(help="cpu | 0 | 0,1 ...")] = None,
    mosaic: Annotated[float | None, typer.Option(help="Xác suất mosaic 0-1.")] = None,
    mixup: Annotated[float | None, typer.Option(help="Xác suất mixup 0-1.")] = None,
    copy_paste: Annotated[
        float | None, typer.Option(help="Vô hiệu với nhãn hộp; xem README.")
    ] = None,
    run_name: Annotated[str | None, typer.Option(help="Tên thư mục kết quả.")] = None,
    dry_run: Annotated[bool, typer.Option(help="Chỉ lập kế hoạch, không huấn luyện.")] = False,
    mock: Annotated[
        bool, typer.Option(help="Bộ huấn luyện/đánh giá GIẢ để chạy thử đường ống.")
    ] = False,
    final_test: Annotated[
        bool, typer.Option(help="Đánh giá cả test/hard_test (chỉ khi đã khóa tham số).")
    ] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Huấn luyện YOLO26, đánh giá val và ghi mAP/P/R theo lớp và theo kích thước vật."""
    from medtrack.train.train_yolo import TrainingAbortError, train_yolo

    cfg = load_config(config_dir)
    aug: dict[str, Any] = {
        k: v
        for k, v in (("mosaic", mosaic), ("mixup", mixup), ("copy_paste", copy_paste))
        if v is not None
    }
    ov: dict[str, Any] = {
        k: v
        for k, v in (("model_size", model_size), ("imgsz", imgsz), ("epochs", epochs),
                     ("batch", batch), ("device", device)) if v is not None
    }  # fmt: skip
    if aug:
        ov["augment"] = aug
    try:
        res = train_yolo(cfg, data, overrides=ov, run_name=run_name, dry_run=dry_run, mock=mock,
                         final_test=final_test)  # fmt: skip
    except TrainingAbortError as exc:
        raise _fail(str(exc)) from exc
    except ValueError as exc:
        raise _fail(f"tham số không hợp lệ: {exc}") from exc
    for w in res.warnings:
        typer.echo(f"[CẢNH BÁO] {w}")
    typer.echo(f"Kế hoạch: {res.plan_path}")
    if dry_run:
        typer.echo("(dry-run: chưa huấn luyện)")
        return
    if res.mock:
        typer.echo(f"CẢNH BÁO: {MOCK_BANNER} Trọng số không phải của mô hình thật.")
    typer.echo(f"Trọng số tốt nhất: {res.best_weights}")
    for ev in res.evals.values():
        _print_eval(ev)
    typer.echo(f"Kết quả: {res.run_dir}")


@yolo_app.command("eval")
def eval_cmd(
    data: Annotated[Path, typer.Option("--data", help="Đường dẫn data.yaml.")],
    out: Annotated[Path, typer.Option("--out", help="Thư mục ghi báo cáo.")],
    weights: Annotated[str | None, typer.Option(help="Trọng số .pt (bỏ trống nếu --mock).")] = None,
    split: Annotated[str, typer.Option(help="val | test | hard_test")] = "val",
    mock: Annotated[
        bool, typer.Option(help="Detector GIẢ (nhãn thật + nhiễu) để thử đường ống.")
    ] = False,
    final_test: Annotated[bool, typer.Option(help="Bắt buộc để đánh giá test/hard_test.")] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Đánh giá mô hình trên một tập; ghi JSON/CSV/Markdown (mAP, P/R theo lớp, kích thước)."""
    from medtrack.perception.yolo_detector import YoloDetector

    cfg = load_config(config_dir)
    if split != "val" and not final_test:
        raise _fail(
            f"Tập {split!r} chỉ được dùng sau khi mọi tham số đã khóa trên val; thêm --final-test."
        )
    ecfg = _eval_cfg(cfg, weights)
    try:
        if mock:
            detector: Any = NoisyOracleDetector(ecfg, seed=cfg.project.seed)
        else:
            if not weights:
                raise _fail("Cần --weights (hoặc dùng --mock).")
            detector = YoloDetector(ecfg.yolo)
        ev = evaluate_dataset(data.parent, split, detector, ecfg, names_from_data_yaml(data))
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    paths = write_detection_report(ev, out)
    _print_eval(ev)
    typer.echo(f"Đã ghi: {paths['markdown']}")


@yolo_app.command("prelabel")
def prelabel_cmd(
    images: Annotated[Path, typer.Option("--images", help="Thư mục ảnh MỚI chưa gán nhãn.")],
    out: Annotated[Path, typer.Option("--out", help="Thư mục kết quả.")],
    weights: Annotated[
        str | None, typer.Option(help="Trọng số .pt hiện có (bỏ trống nếu --mock).")
    ] = None,
    budget: Annotated[int | None, typer.Option(help="Số ảnh chọn để gán nhãn lại.")] = None,
    splits: Annotated[
        Path | None, typer.Option(help="splits.json: loại ảnh của người thuộc val/test.")
    ] = None,
    labeled: Annotated[
        Path | None, typer.Option(help="Dataset YOLO đã có: bỏ qua ảnh trùng tên.")
    ] = None,
    mock: Annotated[bool, typer.Option(help="Detector GIẢ (ngẫu nhiên) để thử đường ống.")] = False,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Tiền gán nhãn ảnh mới, xếp hạng theo độ bất định và xuất XML CVAT để người sửa."""
    from medtrack.data.splits import read_splits
    from medtrack.perception.yolo_detector import YoloDetector
    from medtrack.train.prelabel import MOCK_NOTE, RandomBoxDetector, prelabel_images

    cfg = load_config(config_dir)
    acfg = _eval_cfg(cfg, weights)
    acfg.yolo.conf = cfg.active_learning.floor
    try:
        if mock:
            detector: Any = RandomBoxDetector(acfg, seed=cfg.project.seed)
        else:
            if not weights:
                raise _fail("Cần --weights (hoặc dùng --mock).")
            detector = YoloDetector(acfg.yolo)
        already: set[str] = set()
        if labeled is not None:
            already = {p.name for p in (labeled / "images").rglob("*") if p.is_file()}
        res = prelabel_images(
            images, detector, out, cfg,
            budget=budget,
            splits=read_splits(splits) if splits else None,
            already_labeled=already,
        )  # fmt: skip
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    if res.mock:
        typer.echo(f"CẢNH BÁO: {MOCK_NOTE}")
    for w in res.warnings:
        typer.echo(f"[CẢNH BÁO] {w}")
    counts: dict[str, int] = {}
    for r in res.rows:
        counts[r.status.split(":")[0]] = counts.get(r.status.split(":")[0], 0) + 1
    typer.echo(f"{len(res.rows)} ảnh đã tiền gán; trạng thái: {counts}")
    typer.echo(f"Chọn {len(res.selected)} ảnh ưu tiên (độ tin cậy thấp trước).")
    typer.echo(f"  danh sách: {out / 'priority.csv'}\n  nhập vào CVAT: {out / 'prelabel_cvat.xml'}")


@yolo_app.command("copy-paste")
def copy_paste_cmd(
    data: Annotated[Path, typer.Option("--data", help="Thư mục dataset YOLO (chứa data.yaml).")],
    n: Annotated[int, typer.Option("--n", help="Số ảnh ghép cần sinh.")],
    classes: Annotated[
        str, typer.Option(help="Các lớp cần dán, cách nhau dấu phẩy.")
    ] = "pill,capsule",
    seed: Annotated[int | None, typer.Option(help="Seed.")] = None,
    clean: Annotated[bool, typer.Option(help="Xóa ảnh ghép đã sinh trước đó.")] = True,
    config_dir: ConfigDirOpt = None,
) -> None:
    """Sinh ảnh ghép (copy-paste theo hộp) CHỈ trong tập train."""
    from medtrack.data.cvat_to_yolo import validate_yolo_dataset
    from medtrack.train.copy_paste import copy_paste_augment

    cfg = load_config(config_dir)
    try:
        res = copy_paste_augment(
            data, cfg, n, classes=tuple(c for c in classes.split(",") if c), seed=seed, clean=clean
        )
    except (ValueError, FileNotFoundError) as exc:
        raise _fail(str(exc)) from exc
    for w in res.warnings:
        typer.echo(f"[CẢNH BÁO] {w}")
    typer.echo(f"Đã sinh {res.n_created} ảnh ghép ({res.n_pasted} vật được dán) trong images/train")
    rep = validate_yolo_dataset(data, cfg)
    typer.echo(rep.format())
    if not rep.ok:
        raise typer.Exit(code=1)

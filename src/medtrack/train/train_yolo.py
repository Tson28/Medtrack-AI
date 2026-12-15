"""Huấn luyện YOLO26 và ghi mAP@50, mAP@50-95, P/R từng lớp và theo nhóm kích thước vật.

Luồng: kiểm tra dataset (dừng nếu có lỗi) -> ghi kế hoạch + cấu hình + git hash -> huấn luyện bằng
Ultralytics -> đánh giá tập ``val`` bằng bộ đánh giá của medtrack (có tách theo kích thước) và lưu
cả số liệu ``model.val()`` của Ultralytics để đối chiếu.

Quy tắc chống rò rỉ: tập ``test`` và ``hard_test`` KHÔNG bao giờ được đánh giá trừ khi bật rõ ràng
``final_test`` (chỉ làm sau khi mọi tham số đã khóa trên ``val``).

Tên khóa huấn luyện đã được đối chiếu với ``ultralytics/cfg/default.yaml`` (có test). Tên trọng số
``yolo26{n,s,m}.pt`` là tên Ultralytics công nhận. ``model.train()`` trả về ``DetMetrics``;
``trainer.best`` là ``weights/best.pt``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medtrack.config import AppConfig, YoloTrainConfig, deep_merge
from medtrack.data.cvat_to_yolo import validate_yolo_dataset
from medtrack.eval.detection import (
    DatasetEval,
    NoisyOracleDetector,
    evaluate_dataset,
    names_from_data_yaml,
    write_detection_report,
)
from medtrack.perception.yolo_detector import YoloDetector
from medtrack.runinfo import snapshot_run


class TrainingAbortError(RuntimeError):
    """Dừng trước khi huấn luyện (dataset lỗi, thiếu phụ thuộc, ...)."""


def resolve_weights(model_size: str) -> str:
    """Tên trọng số khởi tạo: ``yolo26{n,s,m}.pt``."""
    return f"yolo26{model_size}.pt"


def apply_overrides(params: YoloTrainConfig, overrides: dict[str, Any] | None) -> YoloTrainConfig:
    """Trộn ghi đè (ví dụ từ CLI) lên tham số huấn luyện và kiểm tra lại."""
    if not overrides:
        return params
    merged = deep_merge(params.model_dump(mode="json"), overrides)
    return YoloTrainConfig.model_validate(merged)


def build_train_args(
    cfg: AppConfig, params: YoloTrainConfig, data_yaml: Path, run_dir: Path
) -> dict[str, Any]:
    """Tham số truyền cho ``YOLO.train``. Mọi khóa đều là khóa hợp lệ của Ultralytics."""
    args: dict[str, Any] = {
        "data": str(Path(data_yaml).resolve()),
        "epochs": params.epochs,
        "imgsz": params.imgsz,
        "batch": params.batch,
        "workers": params.workers,
        "patience": params.patience,
        "cache": params.cache,
        "seed": cfg.project.seed,
        "deterministic": params.deterministic,
        "pretrained": params.pretrained,
        "project": str(Path(run_dir).resolve()),
        "name": "ultralytics",
        "exist_ok": True,
        **params.augment.model_dump(),
    }
    if params.device is not None:
        args["device"] = params.device
    return args


def check_dataset_for_training(
    data_yaml: Path, cfg: AppConfig, params: YoloTrainConfig
) -> tuple[list[str], dict[str, Any]]:
    """Kiểm tra dataset trước khi huấn luyện.

    Returns:
        (cảnh báo, thống kê dataset).

    Raises:
        TrainingAbortError: nếu dataset có lỗi (Ultralytics sẽ âm thầm bỏ dữ liệu hỏng).
    """
    rep = validate_yolo_dataset(Path(data_yaml).parent, cfg)
    if not rep.ok:
        raise TrainingAbortError("Dataset có lỗi, dừng trước khi huấn luyện:\n" + rep.format())
    warnings = list(rep.warnings)
    if params.augment.copy_paste > 0:
        warnings.append(
            "augment.copy_paste > 0 KHÔNG có tác dụng với nhãn chỉ có hộp (Ultralytics cần đa "
            "giác phân đoạn). Dùng `medtrack yolo copy-paste` để tạo ảnh ghép offline."
        )
    if params.imgsz != cfg.yolo.imgsz:
        warnings.append(
            f"imgsz huấn luyện {params.imgsz} khác yolo.imgsz suy luận {cfg.yolo.imgsz}; "
            "nên đặt giống nhau"
        )
    train = rep.stats["splits"].get("train", {})
    sizes = train.get("size_counts", {})
    total = sum(sizes.values())
    if total and sizes.get("small", 0) / total >= params.small_object_hint_share:
        warnings.append(
            f"{sizes['small']}/{total} hộp ở tập train thuộc nhóm 'small': cân nhắc imgsz lớn hơn "
            "(960/1280) hoặc yolo.tiling"
        )
    return warnings, rep.stats


def extract_ultralytics_metrics(metrics: Any) -> dict[str, Any]:
    """Trích số liệu từ ``DetMetrics`` của Ultralytics (``model.val()`` / kết quả ``train()``)."""
    box = metrics.box
    names = dict(metrics.names)
    per_class: dict[str, dict[str, float]] = {}
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[str(names[int(c)])] = {
            "precision": float(p),
            "recall": float(r),
            "ap50": float(ap50),
            "ap50_95": float(ap),
        }
    return {
        "source": "ultralytics model.val() (số liệu gốc của Ultralytics, để đối chiếu)",
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": per_class,
    }


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in ("ultralytics", "torch", "opencv-python-headless", "mediapipe"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class TrainResult:
    """Kết quả một lần chạy."""

    run_dir: Path
    plan_path: Path
    mock: bool
    dry_run: bool
    warnings: list[str] = field(default_factory=list)
    best_weights: Path | None = None
    ultralytics_metrics: dict[str, Any] | None = None
    evals: dict[str, DatasetEval] = field(default_factory=dict)


class _MockTrainer:
    """Bộ huấn luyện GIẢ: không học gì, chỉ ghi tệp best.pt rỗng để chạy thử đường ống."""

    def __init__(self) -> None:
        self.trainer: Any = None

    def train(self, **args: Any) -> None:
        wdir = Path(args["project"]) / args["name"] / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        best = wdir / "best.pt"
        best.write_text("MOCK: không phải trọng số thật\n", encoding="utf-8")

        class _T:
            pass

        t = _T()
        t.best, t.save_dir = best, wdir.parent  # type: ignore[attr-defined]
        self.trainer = t
        return None


def _default_model_factory(weights: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise TrainingAbortError(
            "Chưa cài ultralytics/torch. Chạy: pip install -e '.[vision]' và cài torch phù hợp "
            "với máy (https://pytorch.org). Dùng --dry-run để xem kế hoạch mà không cần torch, "
            "hoặc --mock để chạy thử đường ống."
        ) from exc
    return YOLO(weights)


def train_yolo(
    cfg: AppConfig,
    data_yaml: str | Path,
    *,
    overrides: dict[str, Any] | None = None,
    run_name: str | None = None,
    dry_run: bool = False,
    mock: bool = False,
    final_test: bool = False,
    model_factory: Callable[[str], Any] | None = None,
    detector_factory: Callable[[str, AppConfig], Any] | None = None,
) -> TrainResult:
    """Kiểm tra dataset, huấn luyện YOLO26, đánh giá và ghi kết quả.

    Args:
        overrides: ghi đè lên ``yolo_train`` (ví dụ ``{"model_size": "s", "epochs": 5}``).
        dry_run: chỉ ghi kế hoạch (``train_plan.json``), không huấn luyện.
        mock: dùng bộ huấn luyện và detector GIẢ; mọi đầu ra gắn nhãn mock.
        final_test: đánh giá thêm ``test`` và ``hard_test`` (chỉ khi mọi tham số đã khóa).
        model_factory: tạo mô hình từ đường dẫn trọng số (mặc định ``ultralytics.YOLO``).
        detector_factory: (weights, cfg) -> detector dùng để đánh giá (mặc định ``YoloDetector``).
    """
    data_yaml = Path(data_yaml)
    params = apply_overrides(cfg.yolo_train, overrides)
    warnings, stats = check_dataset_for_training(data_yaml, cfg, params)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = "mock_" if mock else ""
    run_dir = (
        Path(cfg.project.results_dir)
        / "yolo"
        / (run_name or f"{tag}{stamp}_yolo26{params.model_size}_{params.imgsz}")
    )
    if run_dir.exists() and any(run_dir.iterdir()):
        raise TrainingAbortError(f"Thư mục kết quả đã có nội dung: {run_dir} (đổi --run-name)")
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_run(cfg, run_dir, command="medtrack yolo train")

    weights = resolve_weights(params.model_size)
    args = build_train_args(cfg, params, data_yaml, run_dir)
    plan = {
        "mock": mock,
        "dry_run": dry_run,
        "weights_init": weights,
        "train_args": args,
        "dataset": {
            "data_yaml": str(data_yaml.resolve()),
            "sha256": _sha256(data_yaml),
            "stats": stats,
        },
        "warnings": warnings,
        "versions": _versions(),
        "note_eval": "đánh giá bằng medtrack.eval.detection; test/hard_test chỉ khi final_test",
    }
    plan_path = run_dir / "train_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    result = TrainResult(run_dir, plan_path, mock, dry_run, warnings)
    if dry_run:
        return result

    # --- huấn luyện
    factory = (lambda _w: _MockTrainer()) if mock else (model_factory or _default_model_factory)
    model = factory(weights)
    train_metrics = model.train(**args)
    trainer = getattr(model, "trainer", None)
    best = Path(
        getattr(trainer, "best", "") or Path(args["project"]) / args["name"] / "weights" / "best.pt"
    )
    if not best.is_file():
        raise TrainingAbortError(f"Huấn luyện xong nhưng không thấy trọng số tốt nhất: {best}")
    result.best_weights = best
    if train_metrics is not None and not mock:
        result.ultralytics_metrics = extract_ultralytics_metrics(train_metrics)
        (run_dir / "ultralytics_val.json").write_text(
            json.dumps(result.ultralytics_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # --- đánh giá bằng bộ đánh giá của medtrack
    root = data_yaml.parent
    names = names_from_data_yaml(data_yaml)
    splits = [params.eval_split]
    if final_test:
        splits += [s for s in ("test", "hard_test") if (root / "images" / s).is_dir()]
        result.warnings.append(
            "final_test: test/hard_test chỉ được dùng sau khi mọi tham số đã khóa trên val"
        )
    eval_cfg = cfg.model_copy(deep=True)
    d = eval_cfg.eval.detection
    eval_cfg.yolo.conf, eval_cfg.yolo.iou, eval_cfg.yolo.imgsz = (
        d.conf_floor,
        d.nms_iou,
        params.imgsz,
    )
    eval_cfg.yolo.weights = str(best)
    if params.device is not None:
        eval_cfg.yolo.device = params.device
    for split in splits:
        if mock:
            detector: Any = NoisyOracleDetector(eval_cfg, seed=cfg.project.seed)
        elif detector_factory is not None:
            detector = detector_factory(str(best), eval_cfg)
        else:
            detector = YoloDetector(eval_cfg.yolo, model=factory(str(best)))
        ev = evaluate_dataset(root, split, detector, eval_cfg, names)
        write_detection_report(ev, run_dir / f"eval_{split}")
        result.evals[split] = ev
    _write_comparison(result, run_dir)
    return result


def _write_comparison(result: TrainResult, run_dir: Path) -> None:
    """Đối chiếu số của Ultralytics với bộ đánh giá của medtrack (khác biệt nhỏ là bình thường)."""
    if result.ultralytics_metrics is None or "val" not in result.evals:
        return
    own = result.evals["val"].groups["all"]
    ult = result.ultralytics_metrics
    comp = {
        "note": (
            "Ultralytics val dùng bộ nạp riêng (letterbox/rect batch); medtrack chạy predict trên "
            "ảnh gốc. Chênh lệch nhỏ là bình thường; chênh lớn cần điều tra."
        ),
        "map50": {"ultralytics": ult["map50"], "medtrack": own.map50},
        "map50_95": {"ultralytics": ult["map50_95"], "medtrack": own.map50_95},
    }
    if own.map50 is not None:
        comp["abs_diff_map50"] = abs(ult["map50"] - own.map50)
        comp["abs_diff_map50_95"] = abs(ult["map50_95"] - (own.map50_95 or 0.0))
    (run_dir / "ultralytics_vs_medtrack.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

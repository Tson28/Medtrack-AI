"""Đánh giá phát hiện vật thể: mAP@50, mAP@50-95, P/R từng lớp và theo nhóm kích thước vật.

Thuật toán được cài đặt theo mã Ultralytics 8.4.224 (đã đọc nguyên văn, không dựa vào trí nhớ):

* ghép dự đoán với nhãn thật trên TỪNG ẢNH theo thứ tự độ tin cậy giảm dần, mỗi nhãn thật chỉ được
  ghép một lần, chọn nhãn có IoU lớn nhất chưa bị ghép (``_match_iou``);
* AP theo 101 ngưỡng recall của COCO (``compute_ap``);
* P/R báo tại độ tin cậy làm cực đại F1 trung bình đã làm trơn (``ap_per_class``), kèm P/R tại điểm
  vận hành triển khai ``eval.detection.pr_conf``.

Nhóm kích thước theo giao thức COCO: nhãn thật có diện tích (pixel^2 của ảnh gốc) ngoài khoảng
nhóm bị bỏ qua, và dự đoán không ghép được mà diện tích ngoài khoảng cũng bị bỏ qua.

Khác biệt cần biết: lớp không có nhãn thật trong tập/nhóm bị loại khỏi trung bình (giống
Ultralytics); dự đoán thuộc lớp đó không bị tính là dương tính giả.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from medtrack.config import AppConfig, DetectionEvalConfig
from medtrack.data.cvat_to_yolo import SIZE_GROUPS, yolo_line_to_xyxy
from medtrack.schemas import Detection, YoloClass

_EPS = 1e-16
_AP_X = np.linspace(0, 1, 101)  # ngưỡng recall của COCO
GROUPS = ("all", *SIZE_GROUPS)


# --------------------------------------------------------------------------- cấu trúc


@dataclass
class ImageEval:
    """Nhãn thật và dự đoán của một ảnh (hộp xyxy pixel)."""

    image: str
    gt_cls: np.ndarray  # (G,) int
    gt_xyxy: np.ndarray  # (G, 4)
    det_cls: np.ndarray  # (D,) int
    det_conf: np.ndarray  # (D,) float
    det_xyxy: np.ndarray  # (D, 4)


@dataclass
class ClassMetrics:
    """Chỉ số của một lớp (None = không xác định)."""

    n_gt: int
    n_pred: int
    ap50: float
    ap50_95: float
    precision: float | None  # tại conf làm cực đại F1
    recall: float | None
    precision_at_conf: float | None  # tại eval.detection.pr_conf
    recall_at_conf: float | None


@dataclass
class GroupMetrics:
    """Chỉ số của một nhóm (all/small/medium/large). ``map50`` = None nếu không có nhãn thật."""

    group: str
    n_gt: int
    n_pred: int
    map50: float | None = None
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    precision_at_conf: float | None = None
    recall_at_conf: float | None = None
    maxf1_conf: float | None = None
    per_class: dict[str, ClassMetrics] = field(default_factory=dict)


# --------------------------------------------------------------------------- lõi thuật toán


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU từng cặp giữa ``a`` (G, 4) và ``b`` (D, 4) -> (G, D)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None
    )
    ih = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None
    )
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match_detections(
    iou: np.ndarray, thresholds: np.ndarray, ignore: np.ndarray | None = None
) -> np.ndarray:
    """Ghép dự đoán (cột, ĐÃ sắp theo conf giảm dần) với nhãn thật (hàng) tại từng ngưỡng IoU.

    ``iou`` phải đã nhân với mặt nạ cùng-lớp. Trả về (D, T) int8: 1 = đúng, 0 = sai, -1 = bỏ qua
    (ghép vào nhãn thật bị bỏ qua). Nhãn bị bỏ qua chỉ được dùng ở ngưỡng mà không có nhãn thường
    nào đạt ngưỡng đó.
    """
    n_gt, n_det = iou.shape
    n_thr = len(thresholds)
    result = np.zeros((n_det, n_thr), dtype=np.int8)
    if n_gt == 0 or n_det == 0:
        return result
    matched = np.zeros((n_gt, n_thr), dtype=bool)
    has_ignored = ignore is not None and bool(ignore.any())
    cols = np.arange(n_thr)
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0.0, iou[:, j, None])
        if has_ignored:
            ordinary_ok = (available[~ignore] >= thresholds).any(0)
            available[ignore] = available[ignore] * ~ordinary_ok
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        result[j] = hits
        if has_ignored:
            result[j, ignore[k]] *= -1
        matched[k, cols] |= hits
    return result


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """AP theo 101 ngưỡng recall (``ultralytics.utils.metrics.compute_ap``)."""
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(mpre[1 + np.searchsorted(recall, _AP_X)].mean())


def smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    """Làm trơn hộp (``ultralytics.utils.metrics.smooth``)."""
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


@dataclass
class _Accum:
    conf: np.ndarray
    cls: np.ndarray
    tp: np.ndarray  # (N, T) int8
    nt: dict[int, int]
    n_images: int


def _accumulate(
    images: Sequence[ImageEval],
    thresholds: np.ndarray,
    area_range: tuple[float, float] | None,
) -> _Accum:
    confs, clss, tps = [], [], []
    nt: dict[int, int] = {}
    for im in images:
        gt_area = (im.gt_xyxy[:, 2] - im.gt_xyxy[:, 0]) * (im.gt_xyxy[:, 3] - im.gt_xyxy[:, 1])
        det_area = (im.det_xyxy[:, 2] - im.det_xyxy[:, 0]) * (im.det_xyxy[:, 3] - im.det_xyxy[:, 1])
        if area_range is None:
            gt_ignore = np.zeros(len(gt_area), dtype=bool)
            det_out = np.zeros(len(det_area), dtype=bool)
        else:
            lo, hi = area_range
            gt_ignore = ~((gt_area >= lo) & (gt_area < hi))
            det_out = ~((det_area >= lo) & (det_area < hi))
        for c in im.gt_cls[~gt_ignore]:
            nt[int(c)] = nt.get(int(c), 0) + 1
        order = np.argsort(-im.det_conf, kind="stable")
        d_cls, d_conf, d_xyxy, d_out = (
            im.det_cls[order],
            im.det_conf[order],
            im.det_xyxy[order],
            det_out[order],
        )
        iou = box_iou(im.gt_xyxy, d_xyxy) * (im.gt_cls[:, None] == d_cls[None, :])
        res = match_detections(iou, thresholds, gt_ignore if gt_ignore.any() else None)
        res[(res == 0) & d_out[:, None]] = -1  # dự đoán sai nhưng ngoài khoảng kích thước: bỏ qua
        confs.append(d_conf)
        clss.append(d_cls)
        tps.append(res)
    if confs:
        conf, cls, tp = np.concatenate(confs), np.concatenate(clss), np.concatenate(tps)
    else:
        conf, cls, tp = np.zeros(0), np.zeros(0, dtype=int), np.zeros((0, len(thresholds)), np.int8)
    return _Accum(conf, cls, tp, nt, len(images))


def _group_metrics(
    acc: _Accum, group: str, names: list[str], thresholds: np.ndarray, pr_conf: float
) -> GroupMetrics:
    class_ids = sorted(c for c, n in acc.nt.items() if n > 0)
    n_gt = int(sum(acc.nt.values()))
    keep_pred = ~np.all(acc.tp < 0, axis=1) if len(acc.tp) else np.zeros(0, dtype=bool)
    gm = GroupMetrics(group=group, n_gt=n_gt, n_pred=int(keep_pred.sum()))
    if not class_ids:
        return gm
    x = np.linspace(0, 1, 1000)
    nc = len(class_ids)
    ap = np.zeros((nc, len(thresholds)))
    p_curve, r_curve = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    n_pred_cls: list[int] = []
    for ci, c in enumerate(class_ids):
        idx = np.flatnonzero(acc.cls == c)
        idx = idx[np.argsort(-acc.conf[idx], kind="stable")]
        n_pred_cls.append(int((acc.tp[idx, 0] >= 0).sum()) if len(idx) else 0)
        if not len(idx):
            continue
        for j in range(len(thresholds)):
            correct = acc.tp[idx, j]
            scored = idx[correct >= 0]
            correct = correct[correct >= 0] > 0
            tpc = np.cumsum(correct)
            ranks = np.arange(1, len(correct) + 1)
            recall, precision = tpc / acc.nt[c], tpc / np.maximum(ranks, 1)
            ap[ci, j] = compute_ap(recall, precision)
            if j == 0 and correct.size:
                neg_conf = -acc.conf[scored]
                r_curve[ci] = np.interp(-x, neg_conf, recall, left=0)
                p_curve[ci] = np.interp(-x, neg_conf, precision, left=1)
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + _EPS)
    i_best = int(smooth(f1.mean(0), 0.1).argmax())
    i_fix = int(round(min(max(pr_conf, 0.0), 1.0) * (len(x) - 1)))
    gm.map50 = float(ap[:, 0].mean())
    gm.map50_95 = float(ap.mean())
    gm.precision, gm.recall = float(p_curve[:, i_best].mean()), float(r_curve[:, i_best].mean())
    gm.precision_at_conf, gm.recall_at_conf = (
        float(p_curve[:, i_fix].mean()),
        float(r_curve[:, i_fix].mean()),
    )
    gm.maxf1_conf = float(x[i_best])
    for ci, c in enumerate(class_ids):
        gm.per_class[names[c]] = ClassMetrics(
            n_gt=acc.nt[c],
            n_pred=n_pred_cls[ci],
            ap50=float(ap[ci, 0]),
            ap50_95=float(ap[ci].mean()),
            precision=float(p_curve[ci, i_best]),
            recall=float(r_curve[ci, i_best]),
            precision_at_conf=float(p_curve[ci, i_fix]),
            recall_at_conf=float(r_curve[ci, i_fix]),
        )
    return gm


def evaluate_detections(
    images: Sequence[ImageEval], names: list[str], det_cfg: DetectionEvalConfig
) -> dict[str, GroupMetrics]:
    """Tính chỉ số cho nhóm ``all`` và ba nhóm kích thước ``small``/``medium``/``large``."""
    thresholds = np.linspace(det_cfg.iou_start, det_cfg.iou_stop, det_cfg.iou_count)
    lo, hi = det_cfg.size_area_px
    ranges: dict[str, tuple[float, float] | None] = {
        "all": None,
        "small": (0.0, lo),
        "medium": (lo, hi),
        "large": (hi, float("inf")),
    }
    return {
        g: _group_metrics(
            _accumulate(images, thresholds, rng), g, names, thresholds, det_cfg.pr_conf
        )
        for g, rng in ranges.items()
    }


# --------------------------------------------------------------------------- dataset


class _Detector(Protocol):
    name: str

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None: ...


def label_path_for(image_path: Path) -> Path:
    """Đường dẫn nhãn: thay thư mục ``images`` cuối cùng bằng ``labels`` (như Ultralytics)."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Đường dẫn ảnh không có thư mục 'images': {image_path}")


def read_gt(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Đọc nhãn YOLO thành (lớp (G,), xyxy pixel (G, 4)); tệp thiếu = ảnh nền."""
    if not label_path.is_file():
        return np.zeros(0, dtype=int), np.zeros((0, 4))
    cls, boxes = [], []
    for n, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            c, xyxy = yolo_line_to_xyxy(line, width, height)
        except ValueError as exc:
            raise ValueError(f"{label_path}:{n}: {exc}") from exc
        cls.append(c)
        boxes.append(xyxy)
    return np.asarray(cls, dtype=int), np.asarray(boxes, dtype=float).reshape(-1, 4)


@dataclass
class DatasetEval:
    """Kết quả đánh giá một tập của dataset."""

    split: str
    detector: str
    mock: bool
    n_images: int
    n_failed: int
    groups: dict[str, GroupMetrics]
    names: list[str]
    det_cfg: DetectionEvalConfig


def split_image_paths(root: Path, split: str, extensions: Sequence[str]) -> list[Path]:
    """Ảnh của một tập (``root/images/<split>``), sắp theo tên."""
    d = root / "images" / split
    if not d.is_dir():
        raise FileNotFoundError(f"Không có thư mục ảnh của tập {split!r}: {d}")
    exts = {e.lower() for e in extensions}
    return sorted(p for p in d.iterdir() if p.suffix.lower() in exts)


def evaluate_dataset(
    root: str | Path,
    split: str,
    detector: _Detector,
    cfg: AppConfig,
    names: list[str] | None = None,
) -> DatasetEval:
    """Chạy ``detector`` trên mọi ảnh của tập ``split`` rồi tính chỉ số.

    ``detector`` nên được cấu hình với ``conf = eval.detection.conf_floor`` để vẽ đủ đường cong PR.
    Detector có phương thức ``set_context(image_path)`` (bản giả lập) được gọi trước mỗi ảnh.
    Ảnh mà detector trả ``None`` (không chạy được) được tính là không có dự đoán và đếm trong
    ``n_failed``.
    """
    import cv2

    root = Path(root)
    names = names or [c.value for c in cfg.yolo.classes]
    cls_index = {n: i for i, n in enumerate(names)}
    paths = split_image_paths(root, split, cfg.yolo_data.image_extensions)
    items: list[ImageEval] = []
    n_failed = 0
    set_ctx = getattr(detector, "set_context", None)
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            raise ValueError(f"Không đọc được ảnh {p}")
        h, w = frame.shape[:2]
        gt_cls, gt_xyxy = read_gt(label_path_for(p), w, h)
        if set_ctx is not None:
            set_ctx(p)
        dets = detector.detect(frame, None)
        if dets is None:
            n_failed += 1
            dets = []
        dets = [d for d in dets if d.cls.value in cls_index]
        items.append(
            ImageEval(
                image=p.name,
                gt_cls=gt_cls,
                gt_xyxy=gt_xyxy,
                det_cls=np.array([cls_index[d.cls.value] for d in dets], dtype=int),
                det_conf=np.array([d.conf for d in dets], dtype=float),
                det_xyxy=np.array([d.xyxy for d in dets], dtype=float).reshape(-1, 4),
            )
        )
    groups = evaluate_detections(items, names, cfg.eval.detection)
    return DatasetEval(
        split=split,
        detector=detector.name,
        mock=str(detector.name).startswith("mock"),
        n_images=len(items),
        n_failed=n_failed,
        groups=groups,
        names=names,
        det_cfg=cfg.eval.detection,
    )


# --------------------------------------------------------------------------- detector giả


class NoisyOracleDetector:
    """Detector GIẢ: trả lại nhãn thật có nhiễu (bỏ sót, lệch hộp, dương tính giả).

    Chỉ để kiểm thử đường ống đánh giá/tiền gán. Số liệu từ detector này KHÔNG phản ánh bất kỳ mô
    hình nào; mọi báo cáo sinh ra từ nó đều bị gắn nhãn ``mock``.
    """

    name = "mock-noisy-oracle"
    last_latency_ms = 0.0

    def __init__(
        self,
        cfg: AppConfig,
        seed: int = 0,
        drop_prob: float = 0.15,
        jitter_frac: float = 0.06,
        fp_per_image: float = 0.5,
    ) -> None:
        self.names = [c.value for c in cfg.yolo.classes]
        self.rng = np.random.default_rng(seed)
        self.drop_prob, self.jitter_frac, self.fp_per_image = drop_prob, jitter_frac, fp_per_image
        self._gt: tuple[np.ndarray, np.ndarray] = (np.zeros(0, dtype=int), np.zeros((0, 4)))

    def set_context(self, image_path: Path) -> None:
        """Cho biết ảnh sắp được xử lý (để đọc nhãn thật của nó)."""
        import cv2

        im = cv2.imread(str(image_path))
        h, w = im.shape[:2]
        self._gt = read_gt(label_path_for(image_path), w, h)

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None:
        """Nhãn thật có nhiễu + dương tính giả conf thấp."""
        h, w = frame_bgr.shape[:2]
        out: list[Detection] = []

        def add(c: int, box: np.ndarray, conf: float) -> None:
            x1, y1, x2, y2 = (float(v) for v in box)
            x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
            y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
            if x2 - x1 > 1 and y2 - y1 > 1:
                out.append(
                    Detection(
                        cls=YoloClass(self.names[c]),
                        conf=float(np.clip(conf, 0, 1)),
                        xyxy=(x1, y1, x2, y2),
                    )
                )

        for c, box in zip(*self._gt, strict=True):
            if self.rng.random() < self.drop_prob:
                continue
            size = np.array([box[2] - box[0], box[3] - box[1]] * 2)
            jitter = self.rng.normal(0.0, self.jitter_frac, size=4) * size
            add(int(c), box + jitter, 0.5 + 0.5 * self.rng.random())
        for _ in range(int(self.rng.poisson(self.fp_per_image))):
            cx, cy = self.rng.uniform(10, w - 10), self.rng.uniform(10, h - 10)
            r = self.rng.uniform(4, 25)
            add(
                int(self.rng.integers(len(self.names))),
                np.array([cx - r, cy - r, cx + r, cy + r]),
                0.05 + 0.4 * self.rng.random(),
            )
        return sorted(out, key=lambda d: -d.conf)


# --------------------------------------------------------------------------- báo cáo


MOCK_BANNER = (
    "SỐ LIỆU TỪ DETECTOR GIẢ LẬP: chỉ để kiểm thử đường ống đánh giá. "
    "KHÔNG phản ánh hiệu năng của bất kỳ mô hình thật nào."
)


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def result_to_dict(res: DatasetEval) -> dict[str, Any]:
    """Chuyển kết quả sang dict JSON (có cờ ``mock`` và cảnh báo)."""
    d = res.det_cfg
    return {
        "source": "medtrack.eval.detection (cài đặt lại theo thuật toán Ultralytics 8.4.224)",
        "split": res.split,
        "detector": res.detector,
        "mock": res.mock,
        "warning": MOCK_BANNER if res.mock else None,
        "n_images": res.n_images,
        "n_images_detector_failed": res.n_failed,
        "iou_thresholds": [
            round(float(t), 4) for t in np.linspace(d.iou_start, d.iou_stop, d.iou_count)
        ],
        "pr_conf": d.pr_conf,
        "size_area_px": list(d.size_area_px),
        "notes": [
            "precision/recall: tại conf làm cực đại F1 trung bình (cách của Ultralytics)",
            "precision_at_conf/recall_at_conf: tại conf = pr_conf (điểm vận hành triển khai)",
            "lớp không có nhãn thật trong tập/nhóm bị loại khỏi trung bình",
        ],
        "groups": {g: asdict(m) for g, m in res.groups.items()},
    }


def write_detection_report(res: DatasetEval, out_dir: str | Path) -> dict[str, Path]:
    """Ghi ``detection_metrics.json``, ``detection_per_class.csv`` và ``detection_report.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / "detection_metrics.json"
    jpath.write_text(
        json.dumps(result_to_dict(res), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cpath = out / "detection_per_class.csv"
    with cpath.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "class", "n_gt", "n_pred", "ap50", "ap50_95", "precision", "recall",
                    "precision_at_conf", "recall_at_conf", "mock"])  # fmt: skip
        for g, gm in res.groups.items():
            for cname, cm in gm.per_class.items():
                w.writerow([g, cname, cm.n_gt, cm.n_pred, _fmt(cm.ap50), _fmt(cm.ap50_95),
                            _fmt(cm.precision), _fmt(cm.recall), _fmt(cm.precision_at_conf),
                            _fmt(cm.recall_at_conf), res.mock])  # fmt: skip

    lines = [f"# Đánh giá phát hiện vật thể — tập `{res.split}`", ""]
    if res.mock:
        lines += [f"> **CẢNH BÁO — {MOCK_BANNER}**", ""]
    lines += [
        f"Detector: `{res.detector}`; ảnh: {res.n_images}; detector lỗi: {res.n_failed}.",
        f"Ngưỡng kích thước (diện tích pixel²): small < {res.det_cfg.size_area_px[0]:g}, "
        f"medium < {res.det_cfg.size_area_px[1]:g}, large ≥ {res.det_cfg.size_area_px[1]:g}.",
        "",
        "## Theo nhóm kích thước",
        "",
        "| nhóm | n_gt | mAP@50 | mAP@50-95 | P | R | P@conf | R@conf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g, gm in res.groups.items():
        lines.append(
            f"| {g} | {gm.n_gt} | {_fmt(gm.map50)} | {_fmt(gm.map50_95)} | {_fmt(gm.precision)} | "
            f"{_fmt(gm.recall)} | {_fmt(gm.precision_at_conf)} | {_fmt(gm.recall_at_conf)} |"
        )
    lines += ["", "## Theo lớp (mọi kích thước)", "",
              "| lớp | n_gt | AP@50 | AP@50-95 | P | R | P@conf | R@conf |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for cname, cm in res.groups["all"].per_class.items():
        lines.append(
            f"| {cname} | {cm.n_gt} | {_fmt(cm.ap50)} | {_fmt(cm.ap50_95)} | "
            f"{_fmt(cm.precision)} | {_fmt(cm.recall)} | {_fmt(cm.precision_at_conf)} | "
            f"{_fmt(cm.recall_at_conf)} |"
        )
    absent = [n for n in res.names if n not in res.groups["all"].per_class]
    if absent:
        lines += [
            "",
            f"Lớp không có nhãn thật trong tập này (loại khỏi trung bình): {', '.join(absent)}.",
        ]
    lines += [
        "",
        "P/R: tại conf cực đại F1 trung bình; "
        f"P@conf/R@conf: tại conf = {res.det_cfg.pr_conf:g}. "
        "Số mẫu nhỏ làm các chỉ số rất không ổn định.",
    ]
    mpath = out / "detection_report.md"
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": jpath, "csv": cpath, "markdown": mpath}


def names_from_data_yaml(data_yaml: str | Path) -> list[str]:
    """Danh sách tên lớp theo id từ data.yaml."""
    doc = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    names = doc["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)

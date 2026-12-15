"""Tiền gán nhãn ảnh mới bằng mô hình hiện có và chọn ảnh để người sửa (active learning).

Với mỗi ảnh: chạy detector ở conf thấp (``active_learning.floor``), ghi hộp có
``conf >= active_learning.conf`` thành nhãn tiền gán, rồi xếp hạng ảnh theo độ bất định:

    image_conf = min over các lớp có phát hiện của (conf lớn nhất của lớp đó)
    score      = 1 - image_conf        (cao = bất định = ưu tiên gán nhãn trước)

Ảnh không có phát hiện nào xử lý theo ``empty_policy`` (first | last | skip). Ảnh được chọn tối đa
``max_per_clip`` khung mỗi clip để tránh chọn các khung gần trùng.

Chống thiên lệch đánh giá: nếu có ``splits.json``, ảnh của người thuộc val/test/hard_test bị LOẠI
khỏi danh sách chọn (mẫu chọn theo độ bất định là mẫu thiên lệch, không được vào tập đánh giá).
"""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.cvat_to_yolo import clip_of, subject_of, write_cvat_xml, xyxy_to_yolo_line
from medtrack.data.splits import SplitAssignment
from medtrack.perception.yolo_detector import Detector
from medtrack.schemas import Detection, YoloClass

MOCK_NOTE = "DETECTOR GIẢ LẬP: độ tin cậy là ngẫu nhiên, thứ hạng ưu tiên KHÔNG có ý nghĩa."


@dataclass
class PrelabelRow:
    """Một dòng của ``priority.csv``."""

    image: str
    clip: str
    subject: str
    n_dets: int  # số hộp có conf >= active_learning.conf
    image_conf: float | None
    score: float | None
    rank: int | None = None
    status: str = ""  # selected | clip_cap | over_budget | excluded:<lý do> | empty_skip


@dataclass
class PrelabelResult:
    """Kết quả tiền gán nhãn."""

    out_dir: Path
    rows: list[PrelabelRow] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    mock: bool = False
    detector: str = ""
    warnings: list[str] = field(default_factory=list)


def image_confidence(dets: Iterable[Detection], floor: float) -> float | None:
    """``min`` theo lớp của (conf lớn nhất của lớp) trên phát hiện ``>= floor``; None nếu rỗng."""
    best: dict[str, float] = {}
    for d in dets:
        if d.conf >= floor:
            best[d.cls.value] = max(best.get(d.cls.value, 0.0), d.conf)
    return min(best.values()) if best else None


def priority_score(image_conf: float | None, empty_policy: str) -> float | None:
    """Điểm bất định; None = loại (``empty_policy='skip'`` với ảnh rỗng).

    Ảnh rỗng: ``first`` -> 2.0 (trước mọi ảnh), ``last`` -> -1.0 (sau mọi ảnh có phát hiện).
    """
    if image_conf is None:
        return {"first": 2.0, "last": -1.0, "skip": None}[empty_policy]
    return 1.0 - image_conf


def select_for_labeling(
    rows: list[PrelabelRow], budget: int, max_per_clip: int
) -> list[PrelabelRow]:
    """Xếp hạng theo điểm giảm dần (hòa theo tên ảnh) và chọn tối đa ``budget`` ảnh.

    Cập nhật ``rank`` và ``status`` của các dòng đủ điều kiện; trả về các dòng được chọn.
    """
    eligible = [r for r in rows if r.score is not None and not r.status.startswith("excluded")]
    eligible.sort(key=lambda r: (-(r.score or 0.0), r.image))
    per_clip: dict[str, int] = {}
    chosen: list[PrelabelRow] = []
    for rank, r in enumerate(eligible, start=1):
        r.rank = rank
        if len(chosen) >= budget:
            r.status = "over_budget"
        elif per_clip.get(r.clip, 0) >= max_per_clip:
            r.status = "clip_cap"
        else:
            per_clip[r.clip] = per_clip.get(r.clip, 0) + 1
            r.status = "selected"
            chosen.append(r)
    return chosen


class RandomBoxDetector:
    """Detector GIẢ cho tiền gán: hộp và độ tin cậy ngẫu nhiên (có seed). Chỉ để thử đường ống."""

    name = "mock-random"
    last_latency_ms = 0.0

    def __init__(self, cfg: AppConfig, seed: int = 0, max_boxes: int = 3) -> None:
        self.names = [c.value for c in cfg.yolo.classes]
        self.rng = np.random.default_rng(seed)
        self.max_boxes = max_boxes

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None:
        """Số hộp ngẫu nhiên, vị trí ngẫu nhiên, conf ngẫu nhiên."""
        h, w = frame_bgr.shape[:2]
        out = []
        for _ in range(int(self.rng.integers(0, self.max_boxes + 1))):
            bw, bh = self.rng.uniform(0.05, 0.3) * w, self.rng.uniform(0.05, 0.3) * h
            x, y = self.rng.uniform(0, w - bw), self.rng.uniform(0, h - bh)
            cls = YoloClass(self.names[int(self.rng.integers(len(self.names)))])
            out.append(
                Detection(
                    cls=cls, conf=float(self.rng.uniform(0.05, 0.99)), xyxy=(x, y, x + bw, y + bh)
                )
            )
        return sorted(out, key=lambda d: -d.conf)


def prelabel_images(
    images_dir: str | Path,
    detector: Detector,
    out_dir: str | Path,
    cfg: AppConfig,
    *,
    budget: int | None = None,
    splits: SplitAssignment | None = None,
    already_labeled: set[str] | None = None,
    copy_selected: bool = True,
) -> PrelabelResult:
    """Tiền gán nhãn mọi ảnh trong ``images_dir``, xếp hạng và chọn ảnh cần gán nhãn lại.

    Ghi vào ``out_dir``: ``labels_pseudo/*.txt`` (YOLO + conf ở cột 6, cho mọi ảnh),
    ``priority.csv``, ``selected_images.txt``, ``prelabel_cvat.xml`` (CHỈ ảnh được chọn, để nhập vào
    CVAT và sửa), ``selected_images/`` (bản sao ảnh được chọn) và ``prelabel_report.json``.

    Args:
        detector: nên cấu hình ``conf = active_learning.floor``.
        splits: nếu có, ảnh của người thuộc val/test/hard_test bị loại khỏi danh sách chọn.
        already_labeled: tên tệp ảnh đã có nhãn (bỏ qua).
    """
    import cv2

    al = cfg.active_learning
    budget = al.budget if budget is None else budget
    images_dir, out = Path(images_dir), Path(out_dir)
    exts = {e.lower() for e in cfg.yolo_data.image_extensions}
    paths = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"Không có ảnh nào trong {images_dir}")
    mapping = splits.subject_to_split() if splits is not None else {}
    names = [c.value for c in cfg.yolo.classes]
    (out / "labels_pseudo").mkdir(parents=True, exist_ok=True)

    res = PrelabelResult(out, detector=detector.name, mock=str(detector.name).startswith("mock"))
    boxes_for: dict[str, tuple[int, int, list[tuple[str, tuple[float, float, float, float]]]]] = {}
    for p in paths:
        if already_labeled and p.name in already_labeled:
            continue
        frame = cv2.imread(str(p))
        if frame is None:
            res.warnings.append(f"Không đọc được ảnh {p.name}, bỏ qua")
            continue
        h, w = frame.shape[:2]
        dets = detector.detect(frame, None)
        if dets is None:
            res.warnings.append(f"Detector không chạy được trên {p.name}")
            dets = []
        kept = [d for d in dets if d.conf >= al.conf]
        lines = [
            xyxy_to_yolo_line(names.index(d.cls.value), d.xyxy, w, h) + f" {d.conf:.4f}"
            for d in kept
        ]
        (out / "labels_pseudo" / f"{p.stem}.txt").write_text(
            "".join(ln + "\n" for ln in lines), encoding="utf-8"
        )
        boxes_for[p.name] = (w, h, [(d.cls.value, d.xyxy) for d in kept])
        subj = subject_of(p.name, cfg.yolo_data.subject_regex) or ""
        row = PrelabelRow(
            image=p.name,
            clip=clip_of(p.name, cfg.yolo_data.clip_regex),
            subject=subj,
            n_dets=len(kept),
            image_conf=image_confidence(dets, al.floor),
            score=None,
        )
        row.score = priority_score(row.image_conf, al.empty_policy)
        if splits is not None:
            if not subj:
                row.status = "excluded:không rõ mã người"
            elif mapping.get(subj) in {"val", "test", "hard_test"}:
                row.status = f"excluded:người thuộc tập {mapping[subj]}"
        if row.score is None and not row.status:
            row.status = "empty_skip"
        res.rows.append(row)

    chosen = select_for_labeling(res.rows, budget, al.max_per_clip)
    res.selected = [r.image for r in chosen]
    res.rows.sort(key=lambda r: (r.rank is None, r.rank or 0, r.image))

    with (out / "priority.csv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            ["rank", "image", "clip", "subject", "n_dets", "image_conf", "score", "status", "mock"]
        )
        for r in res.rows:
            wr.writerow([
                r.rank if r.rank is not None else "", r.image, r.clip, r.subject, r.n_dets,
                "" if r.image_conf is None else f"{r.image_conf:.4f}",
                "" if r.score is None else f"{r.score:.4f}", r.status, res.mock,
            ])  # fmt: skip
    (out / "selected_images.txt").write_text(
        "".join(f"{n}\n" for n in res.selected), encoding="utf-8"
    )
    write_cvat_xml(
        out / "prelabel_cvat.xml",
        [(n, *boxes_for[n]) for n in res.selected],
        names,
        task_name="prelabel-round",
    )
    if copy_selected:
        (out / "selected_images").mkdir(exist_ok=True)
        by_name = {p.name: p for p in paths}
        for n in res.selected:
            shutil.copy2(by_name[n], out / "selected_images" / n)
    report: dict[str, Any] = {
        "mock": res.mock,
        "warning": MOCK_NOTE if res.mock else None,
        "detector": res.detector,
        "n_images": len(res.rows),
        "n_selected": len(res.selected),
        "budget": budget,
        "conf": al.conf,
        "floor": al.floor,
        "empty_policy": al.empty_policy,
        "max_per_clip": al.max_per_clip,
        "status_counts": {
            s: sum(1 for r in res.rows if r.status.split(":")[0] == s)
            for s in sorted({r.status.split(":")[0] for r in res.rows})
        },  # fmt: skip
        "warnings": res.warnings,
    }
    (out / "prelabel_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res

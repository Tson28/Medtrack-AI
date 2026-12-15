"""Chuyển nhãn CVAT ("CVAT for images 1.1") sang định dạng YOLO + data.yaml, kiểm tra nhãn.

Định dạng XML đã đối chiếu với tài liệu chính thức của CVAT (``format-cvat.md``: phần tử
``<image id name width height>``, ``<box label xtl ytl xbr ybr occluded z_order>``, ``rotation``,
``<polygon points="x,y;x,y">``) và mã đọc của Datumaro. Định dạng dataset YOLO đã đối chiếu với mã
Ultralytics (``img2label_paths``: thay thư mục ``images`` cuối cùng bằng ``labels`` và đuôi bằng
``.txt``; mỗi dòng nhãn có đúng 5 cột; ``names`` là ánh xạ id -> tên).

Nguyên tắc:
* Chia tập THEO NGƯỜI (mã người lấy từ tên ảnh); các khung cùng một video luôn ở cùng một tập.
* Gán người vào tập là ỔN ĐỊNH qua các vòng (``splits.json``): người đã có tập không bao giờ bị
  chuyển, kể cả khi thêm dữ liệu mới.
* Ultralytics âm thầm bỏ ảnh có nhãn hỏng và xóa dòng nhãn trùng; ở đây mọi lỗi đó được báo trước.
* Chỉ chấp nhận XML từ nguồn tin cậy (dùng ``xml.etree`` của thư viện chuẩn).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from medtrack.config import AppConfig, SplitConfig
from medtrack.data.splits import SplitAssignment, make_splits, read_splits, write_splits
from medtrack.data.validate import ValidationReport

SPLITS = ("train", "val", "test", "hard_test")
SIZE_GROUPS = ("small", "medium", "large")


class CvatFormatError(ValueError):
    """XML không đúng định dạng CVAT for images."""


# --------------------------------------------------------------------------- cấu trúc


@dataclass(frozen=True)
class RawBox:
    """Một hộp đọc từ CVAT (đã đổi sang hộp bao trục-song-song, pixel)."""

    label: str
    xyxy: tuple[float, float, float, float]
    shape: str  # box | polygon | ellipse
    occluded: bool = False


@dataclass
class CvatImage:
    """Một ảnh và các hộp của nó."""

    name: str
    width: int
    height: int
    boxes: list[RawBox] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)  # loại hình bị bỏ qua -> số lượng

    @property
    def basename(self) -> str:
        """Tên tệp không kèm thư mục."""
        return Path(self.name).name


# --------------------------------------------------------------------------- hình học


def rotated_box_aabb(
    xtl: float, ytl: float, xbr: float, ybr: float, rotation_deg: float = 0.0
) -> tuple[float, float, float, float]:
    """Hộp bao trục-song-song của hình chữ nhật CVAT xoay quanh tâm ``rotation_deg`` độ.

    Kết quả không phụ thuộc quy ước chiều quay (chữ nhật đối xứng qua tâm).
    """
    cx, cy = (xtl + xbr) / 2.0, (ytl + ybr) / 2.0
    w, h = xbr - xtl, ybr - ytl
    th = math.radians(rotation_deg)
    hw = (abs(w * math.cos(th)) + abs(h * math.sin(th))) / 2.0
    hh = (abs(w * math.sin(th)) + abs(h * math.cos(th))) / 2.0
    return cx - hw, cy - hh, cx + hw, cy + hh


def ellipse_aabb(
    cx: float, cy: float, rx: float, ry: float, rotation_deg: float = 0.0
) -> tuple[float, float, float, float]:
    """Hộp bao trục-song-song của elip (bán trục rx, ry) xoay ``rotation_deg`` độ."""
    th = math.radians(rotation_deg)
    hw = math.hypot(rx * math.cos(th), ry * math.sin(th))
    hh = math.hypot(rx * math.sin(th), ry * math.cos(th))
    return cx - hw, cy - hh, cx + hw, cy + hh


def polygon_aabb(points: str) -> tuple[float, float, float, float]:
    """Hộp bao của chuỗi điểm CVAT ``"x0,y0;x1,y1;..."``."""
    try:
        pts = [tuple(float(v) for v in p.split(",")) for p in points.strip().split(";") if p]
        arr = np.array(pts, dtype=np.float64)
    except ValueError as exc:
        raise CvatFormatError(f"points không hợp lệ: {points[:40]!r}") from exc
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 1:
        raise CvatFormatError(f"points không hợp lệ: {points[:40]!r}")
    return (
        float(arr[:, 0].min()),
        float(arr[:, 1].min()),
        float(arr[:, 0].max()),
        float(arr[:, 1].max()),
    )


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU của hai hộp xyxy."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xyxy_to_yolo_line(cls_id: int, xyxy: tuple[float, float, float, float], w: int, h: int) -> str:
    """Một dòng nhãn YOLO: ``class xc yc w h`` (chuẩn hóa theo kích thước ảnh)."""
    x1, y1, x2, y2 = xyxy
    return (
        f"{cls_id} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
    )


def yolo_line_to_xyxy(line: str, w: int, h: int) -> tuple[int, tuple[float, float, float, float]]:
    """Đọc một dòng nhãn YOLO về (lớp, xyxy pixel); ném ValueError nếu sai cú pháp."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"cần đúng 5 cột, nhận {len(parts)}")
    cls_f = float(parts[0])
    if cls_f != int(cls_f) or cls_f < 0:
        raise ValueError(f"lớp phải là số nguyên không âm: {parts[0]}")
    xc, yc, bw, bh = (float(p) for p in parts[1:])
    if not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
        raise ValueError("giá trị không hữu hạn")
    return int(cls_f), ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)


# --------------------------------------------------------------------------- đọc CVAT


def _num(el: ET.Element, attr: str, image: str) -> float:
    try:
        return float(el.attrib[attr])
    except (KeyError, ValueError) as exc:
        raise CvatFormatError(
            f"ảnh {image!r}: <{el.tag}> thiếu hoặc sai thuộc tính {attr!r}"
        ) from exc


def parse_cvat_xml(path: str | Path, polygons_as_boxes: bool = False) -> list[CvatImage]:
    """Đọc tệp XML "CVAT for images 1.1".

    Hộp ``<box>`` (có thể xoay) luôn được nhận. ``<polygon>``/``<ellipse>`` chỉ nhận khi
    ``polygons_as_boxes``; các loại khác (polyline, points, tag, mask, cuboid, skeleton) bị bỏ qua
    và đếm trong ``CvatImage.skipped``.

    Raises:
        CvatFormatError: không phải CVAT for images (ví dụ xuất video có ``<track>``), hoặc thiếu
            thuộc tính bắt buộc.
    """
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise CvatFormatError(f"{path}: XML hỏng: {exc}") from exc
    if root.tag != "annotations":
        raise CvatFormatError(f"{path}: phần tử gốc phải là <annotations>, nhận <{root.tag}>")
    if root.find("track") is not None:
        raise CvatFormatError(
            f"{path}: chứa <track> (nhãn video). Hãy xuất 'CVAT for images 1.1' (theo khung ảnh)."
        )
    images: list[CvatImage] = []
    for el in root.findall("image"):
        name = el.attrib.get("name")
        if not name:
            raise CvatFormatError(f"{path}: <image> thiếu 'name'")
        img = CvatImage(name, int(_num(el, "width", name)), int(_num(el, "height", name)))
        for child in el:
            tag = child.tag
            label = child.attrib.get("label", "")
            occluded = child.attrib.get("occluded") == "1"
            if tag == "box":
                xyxy = rotated_box_aabb(
                    _num(child, "xtl", name),
                    _num(child, "ytl", name),
                    _num(child, "xbr", name),
                    _num(child, "ybr", name),
                    float(child.attrib.get("rotation", "0") or 0),
                )
                img.boxes.append(RawBox(label, xyxy, "box", occluded))
            elif tag == "polygon" and polygons_as_boxes:
                img.boxes.append(
                    RawBox(label, polygon_aabb(child.attrib.get("points", "")), "polygon", occluded)
                )
            elif tag == "ellipse" and polygons_as_boxes:
                xyxy = ellipse_aabb(
                    _num(child, "cx", name),
                    _num(child, "cy", name),
                    _num(child, "rx", name),
                    _num(child, "ry", name),
                    float(child.attrib.get("rotation", "0") or 0),
                )
                img.boxes.append(RawBox(label, xyxy, "ellipse", occluded))
            else:
                img.skipped[tag] += 1
        images.append(img)
    return images


# --------------------------------------------------------------------------- viết CVAT


def write_cvat_xml(
    path: str | Path,
    images: list[tuple[str, int, int, list[tuple[str, tuple[float, float, float, float]]]]],
    labels: list[str],
    task_name: str = "medtrack",
) -> None:
    """Ghi XML "CVAT for images 1.1" (để nhập nhãn tiền gán hoặc dựng dữ liệu thử).

    Chỉ dùng các thuộc tính có trong tài liệu CVAT cho ``<box>``. Không giống từng byte với tệp CVAT
    xuất ra; cần nhập thử vào CVAT thật để xác nhận (chưa làm được trong môi trường phát triển).

    Args:
        images: danh sách (tên ảnh, rộng, cao, [(nhãn, xyxy pixel), ...]).
        labels: tên các lớp (đưa vào ``<meta>``).
    """
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(ET.SubElement(root, "meta"), "task")
    ET.SubElement(meta, "name").text = task_name
    ET.SubElement(meta, "size").text = str(len(images))
    ET.SubElement(meta, "mode").text = "annotation"
    lab_el = ET.SubElement(meta, "labels")
    for name in labels:
        lab = ET.SubElement(lab_el, "label")
        ET.SubElement(lab, "name").text = name
        ET.SubElement(lab, "type").text = "rectangle"
        ET.SubElement(lab, "attributes")
    for i, (name, w, h, boxes) in enumerate(images):
        im = ET.SubElement(root, "image", id=str(i), name=name, width=str(w), height=str(h))
        for label, (x1, y1, x2, y2) in boxes:
            ET.SubElement(
                im,
                "box",
                label=label,
                occluded="0",
                xtl=f"{x1:.2f}",
                ytl=f"{y1:.2f}",
                xbr=f"{x2:.2f}",
                ybr=f"{y2:.2f}",
                z_order="0",
            )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


# --------------------------------------------------------------------------- tiện ích


def class_names(cfg: AppConfig) -> list[str]:
    """Tên lớp theo thứ tự id (= ``yolo.classes``); thứ tự này KHÔNG được đổi giữa các vòng."""
    return [c.value for c in cfg.yolo.classes]


def read_image_size(path: Path) -> tuple[int, int] | None:
    """(rộng, cao) của ảnh sau khi áp hướng EXIF, hoặc None nếu không đọc được."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise RuntimeError("Cần opencv: pip install -e '.[vision]'") from exc
    im = cv2.imread(str(path))
    if im is None:
        return None
    return int(im.shape[1]), int(im.shape[0])


def load_subject_map(path: str | Path) -> dict[str, str]:
    """Đọc CSV (cột ``image``, ``subject_id``) -> ánh xạ tên tệp -> mã người."""
    out: dict[str, str] = {}
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not {"image", "subject_id"} <= set(reader.fieldnames):
            raise ValueError("CSV phải có cột 'image' và 'subject_id'")
        for row in reader:
            out[Path(row["image"]).name] = row["subject_id"]
    return out


def subject_of(name: str, regex: str, mapping: dict[str, str] | None = None) -> str | None:
    """Mã người của ảnh: ưu tiên bảng ánh xạ, rồi regex trên tên tệp; None nếu không rõ."""
    base = Path(name).name
    if mapping and base in mapping:
        return mapping[base]
    m = re.match(regex, base)
    return m.group("subject") if m else None


def clip_of(name: str, regex: str) -> str:
    """Clip (video) của một ảnh; nếu regex không khớp thì dùng nguyên tên tệp bỏ đuôi."""
    base = Path(name).name
    m = re.match(regex, base)
    return m.group("clip") if m else Path(base).stem


def size_group(area_px2: float, bounds: tuple[float, float]) -> str:
    """Nhóm kích thước theo diện tích hộp: small < a, medium < b, large >= b."""
    if area_px2 < bounds[0]:
        return "small"
    return "medium" if area_px2 < bounds[1] else "large"


def _hash_split(subject: str, seed: int, ratios: SplitConfig) -> str:
    """Gán người MỚI vào train/val/test một cách tất định (sha256, không phụ thuộc thứ tự)."""
    h = hashlib.sha256(f"{seed}:{subject}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    if u < ratios.train:
        return "train"
    return "val" if u < ratios.train + ratios.val else "test"


def write_data_yaml(out_dir: Path, names: list[str], splits_present: set[str]) -> Path:
    """Ghi data.yaml (không có khóa ``path``: gốc dataset = thư mục chứa tệp này)."""
    data: dict[str, Any] = {"train": "images/train", "val": "images/val"}
    if "test" in splits_present:
        data["test"] = "images/test"
    data["names"] = dict(enumerate(names))
    path = out_dir / "data.yaml"
    header = (
        "# Sinh bởi medtrack cvat-to-yolo. Thứ tự lớp = yolo.classes; không đổi giữa các vòng.\n"
    )
    path.write_text(
        header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


# --------------------------------------------------------------------------- chuyển đổi


@dataclass
class ConversionResult:
    """Kết quả chuyển đổi."""

    out_dir: Path
    n_images: int = 0
    n_boxes: int = 0
    n_background: int = 0
    per_split: dict[str, dict[str, int]] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    skipped_shapes: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    splits: SplitAssignment | None = None
    written: bool = False

    @property
    def ok(self) -> bool:
        """True nếu không có lỗi."""
        return not self.errors


@dataclass
class _Prepared:
    image: CvatImage
    src: Path
    split: str = ""
    subject: str = ""
    lines: list[str] = field(default_factory=list)


def _index_images(images_dir: Path, exts: set[str]) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for p in sorted(images_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            idx.setdefault(p.name, []).append(p)
    return idx


def convert_cvat_to_yolo(
    xml_paths: list[Path],
    images_dir: Path,
    out_dir: Path,
    cfg: AppConfig,
    *,
    subject_map: dict[str, str] | None = None,
    hard_subjects: tuple[str, ...] = (),
    new_subject_split: str = "auto",
    on_duplicate: str = "error",
    seed: int | None = None,
    dry_run: bool = False,
) -> ConversionResult:
    """Chuyển một hay nhiều tệp CVAT XML sang dataset YOLO trong ``out_dir``.

    Nếu ``out_dir/splits.json`` đã có (vòng trước), người đã có tập được GIỮ NGUYÊN; người mới
    được gán theo ``new_subject_split``: ``"auto"`` (băm tất định theo tỉ lệ cấu hình) hoặc
    ``"train"`` (dùng cho ảnh chọn bằng active learning, vì mẫu chọn thiên lệch không được vào
    val/test).

    Args:
        on_duplicate: ảnh trùng tên (giữa các XML hoặc với dataset đã có): ``error`` | ``newest``
            (ghi đè bằng bản mới) | ``skip`` (giữ bản cũ).
        dry_run: chỉ kiểm tra, không ghi tệp.

    Nếu có lỗi thì KHÔNG ghi gì (``ConversionResult.written`` = False).
    """
    dcfg = cfg.yolo_data
    names = class_names(cfg)
    cls_id = {n: i for i, n in enumerate(names)}
    seed = cfg.project.seed if seed is None else seed
    res = ConversionResult(out_dir=out_dir)
    if on_duplicate not in {"error", "newest", "skip"}:
        raise ValueError("on_duplicate phải là error | newest | skip")
    if new_subject_split not in {"auto", "train"}:
        raise ValueError("new_subject_split phải là auto | train")

    # 1. đọc XML, xử lý ảnh trùng tên
    chosen: dict[str, CvatImage] = {}
    for xp in xml_paths:
        for img in parse_cvat_xml(xp, dcfg.polygons_as_boxes):
            key = img.basename
            if key in chosen:
                if on_duplicate == "error":
                    res.errors.append(f"Ảnh trùng tên {key!r} (có trong nhiều XML hoặc lặp lại)")
                    continue
                if on_duplicate == "skip":
                    continue
            chosen[key] = img
    if not chosen and not res.errors:
        res.errors.append("Không có ảnh nào trong các tệp CVAT")

    # 2. tìm tệp ảnh, kiểm kích thước
    exts = {e.lower() for e in dcfg.image_extensions}
    index = _index_images(images_dir, exts) if images_dir.is_dir() else {}
    if not images_dir.is_dir():
        res.errors.append(f"Không có thư mục ảnh: {images_dir}")
    prepared: list[_Prepared] = []
    for key, img in sorted(chosen.items()):
        cands = index.get(key, [])
        if not cands:
            res.errors.append(f"Thiếu tệp ảnh cho {img.name!r} trong {images_dir}")
            continue
        if len(cands) > 1:
            res.errors.append(
                f"Tên ảnh {key!r} mơ hồ: có {len(cands)} tệp trùng tên trong {images_dir}"
            )
            continue
        size = read_image_size(cands[0])
        if size is None:
            res.errors.append(f"Không đọc được ảnh {cands[0]}")
            continue
        if size != (img.width, img.height):
            res.errors.append(
                f"Ảnh {key!r}: kích thước thật {size[0]}x{size[1]} khác XML "
                f"{img.width}x{img.height} (kiểm tra xoay EXIF / ảnh đã đổi cỡ)"
            )
            continue
        prepared.append(_Prepared(img, cands[0]))

    # 3. hộp -> dòng nhãn YOLO
    unknown: Counter = Counter()
    n_clipped = n_dups = 0
    for p in prepared:
        img = p.image
        for kind, n in img.skipped.items():
            res.skipped_shapes[kind] = res.skipped_shapes.get(kind, 0) + n
        kept: list[tuple[int, tuple[float, float, float, float]]] = []
        for b in img.boxes:
            label = dcfg.label_aliases.get(b.label, b.label)
            if label not in cls_id:
                unknown[b.label] += 1
                continue
            x1, y1, x2, y2 = b.xyxy
            over = max(-x1, -y1, x2 - img.width, y2 - img.height, 0.0)
            if over > dcfg.coord_tolerance_px:
                n_clipped += 1
            x1, x2 = min(max(x1, 0.0), img.width), min(max(x2, 0.0), img.width)
            y1, y2 = min(max(y1, 0.0), img.height), min(max(y2, 0.0), img.height)
            if x2 - x1 < dcfg.min_box_px or y2 - y1 < dcfg.min_box_px:
                res.errors.append(
                    f"Ảnh {img.name!r}: hộp {b.label!r} quá nhỏ/suy biến sau khi cắt vào ảnh "
                    f"({x2 - x1:.1f}x{y2 - y1:.1f}px < {dcfg.min_box_px}px)"
                )
                continue
            box = (x1, y1, x2, y2)
            if any(c == cls_id[label] and iou_xyxy(box, o) >= dcfg.duplicate_iou for c, o in kept):
                n_dups += 1
                continue
            kept.append((cls_id[label], box))
        p.lines = [xyxy_to_yolo_line(c, box, img.width, img.height) for c, box in kept]
        for c, _ in kept:
            res.class_counts[names[c]] = res.class_counts.get(names[c], 0) + 1
    for label, n in unknown.items():
        res.errors.append(
            f"Nhãn CVAT {label!r} ({n} hộp) không thuộc các lớp {names}; "
            "đặt yolo_data.label_aliases nếu chỉ khác cách viết"
        )
    if n_clipped:
        res.warnings.append(
            f"{n_clipped} hộp tràn khỏi ảnh quá {dcfg.coord_tolerance_px}px, đã cắt"
        )
    if n_dups:
        res.warnings.append(
            f"Đã bỏ {n_dups} hộp trùng (cùng lớp, IoU >= {dcfg.duplicate_iou}) để tránh nhãn đôi"
        )
    for kind, n in res.skipped_shapes.items():
        res.warnings.append(f"Bỏ qua {n} hình loại <{kind}> (chỉ nhận hộp; xem polygons_as_boxes)")

    # 4. mã người + tập
    split_path = out_dir / cfg.data.splits_file
    existing = read_splits(split_path) if split_path.is_file() else None
    bad_subject = []
    for p in prepared:
        s = subject_of(p.image.name, dcfg.subject_regex, subject_map)
        if s is None:
            bad_subject.append(p.image.name)
        else:
            p.subject = s
    if bad_subject:
        res.errors.append(
            f"Không xác định được mã người của {len(bad_subject)} ảnh (ví dụ {bad_subject[:3]}); "
            "đặt yolo_data.subject_regex hoặc dùng --subject-map. Không đoán vì có nguy cơ rò rỉ."
        )
    if res.errors:
        res.n_images = len(prepared)
        return res

    subjects = sorted({p.subject for p in prepared})
    split = _assign_splits(subjects, existing, cfg, hard_subjects, new_subject_split, seed, res)
    if split is None:
        return res
    mapping = split.subject_to_split()
    for p in prepared:
        p.split = mapping[p.subject]

    # 5. thống kê + ảnh trùng với dataset đã có
    for sp in SPLITS:
        res.per_split[sp] = {"images": 0, "boxes": 0, "background": 0}
    for p in prepared:
        st = res.per_split[p.split]
        st["images"] += 1
        st["boxes"] += len(p.lines)
        st["background"] += 0 if p.lines else 1
    res.n_images = len(prepared)
    res.n_boxes = sum(len(p.lines) for p in prepared)
    res.n_background = sum(1 for p in prepared if not p.lines)
    res.splits = split

    clash = [
        p for p in prepared
        if any((out_dir / "images" / sp / p.src.name).exists() for sp in SPLITS)
    ]  # fmt: skip
    if clash and on_duplicate == "error":
        res.errors.append(
            f"{len(clash)} ảnh đã có trong {out_dir} (ví dụ {clash[0].src.name!r}); "
            "dùng --on-duplicate newest|skip"
        )
        return res
    if on_duplicate == "skip":
        skip_names = {p.src.name for p in clash}
        prepared = [p for p in prepared if p.src.name not in skip_names]
    if dry_run:
        return res

    # 6. ghi tệp
    for p in prepared:
        for sp in SPLITS:  # ảnh ghi đè không được để lại bản ở tập khác
            old = out_dir / "images" / sp / p.src.name
            if sp != p.split and old.exists():
                old.unlink()
                (out_dir / "labels" / sp / f"{old.stem}.txt").unlink(missing_ok=True)
        (out_dir / "images" / p.split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / p.split).mkdir(parents=True, exist_ok=True)
        dst = out_dir / "images" / p.split / p.src.name
        if dcfg.copy_images:
            shutil.copy2(p.src, dst)
        else:
            dst.unlink(missing_ok=True)
            dst.symlink_to(p.src.resolve())
        (out_dir / "labels" / p.split / f"{p.src.stem}.txt").write_text(
            "".join(line + "\n" for line in p.lines), encoding="utf-8"
        )
    present = {sp for sp in SPLITS if (out_dir / "images" / sp).is_dir()}
    write_data_yaml(out_dir, names, present)
    write_splits(split_path, split)
    report = {
        "n_images": res.n_images,
        "n_boxes": res.n_boxes,
        "n_background": res.n_background,
        "per_split": res.per_split,
        "class_counts": res.class_counts,
        "skipped_shapes": res.skipped_shapes,
        "warnings": res.warnings,
        "sources": [Path(x).name for x in xml_paths],
    }
    (out_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    res.written = True
    return res


def _assign_splits(
    subjects: list[str],
    existing: SplitAssignment | None,
    cfg: AppConfig,
    hard_subjects: tuple[str, ...],
    new_subject_split: str,
    seed: int,
    res: ConversionResult,
) -> SplitAssignment | None:
    """Gán người vào tập, giữ nguyên người đã có tập."""
    if existing is None:
        try:
            return make_splits(
                subjects, cfg.data.split, seed, [s for s in hard_subjects if s in subjects]
            )
        except ValueError as exc:
            res.errors.append(f"Không chia được tập theo người: {exc}")
            return None
    out = existing.model_copy(deep=True)
    known = out.subject_to_split()
    for s in subjects:
        if s in known:
            continue
        if s in hard_subjects:
            target = "hard_test"
        elif new_subject_split == "train":
            target = "train"
        else:
            target = _hash_split(s, seed, cfg.data.split)
        getattr(out, target).append(s)
        getattr(out, target).sort()
        res.warnings.append(f"Người mới {s!r} -> {target}")
    out.assert_disjoint()
    return out


# --------------------------------------------------------------------------- kiểm tra dataset YOLO


def validate_yolo_dataset(
    root: str | Path, cfg: AppConfig, check_images: bool = True
) -> ValidationReport:
    """Kiểm tra dataset YOLO đã chuyển (hoặc dựng tay) trước khi huấn luyện.

    Bắt các lỗi mà Ultralytics xử lý âm thầm (bỏ ảnh có nhãn hỏng, xóa dòng nhãn trùng) và các
    lỗi rò rỉ (ảnh nằm sai tập so với ``splits.json``).
    """
    root = Path(root)
    rep = ValidationReport()
    dcfg = cfg.yolo_data
    names = class_names(cfg)
    ydoc: dict[str, Any] = {}
    ypath = root / "data.yaml"
    if not ypath.is_file():
        rep.errors.append("Thiếu data.yaml")
    else:
        ydoc = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
        for key in ("train", "val", "names"):
            if key not in ydoc:
                rep.errors.append(f"data.yaml thiếu khóa {key!r}")
        got = ydoc.get("names")
        if isinstance(got, dict) and [got.get(i) for i in range(len(got))] != names:
            rep.errors.append(f"names trong data.yaml {got} không khớp yolo.classes {names}")
        if isinstance(got, list) and got != names:
            rep.errors.append(f"names trong data.yaml {got} không khớp yolo.classes {names}")
    exts = {e.lower() for e in dcfg.image_extensions}
    split_file = root / cfg.data.splits_file
    mapping: dict[str, str] = {}
    if split_file.is_file():
        try:
            sp = read_splits(split_file)
            sp.assert_disjoint()
            mapping = sp.subject_to_split()
        except Exception as exc:
            rep.errors.append(f"{cfg.data.splits_file} không hợp lệ: {exc}")
    else:
        rep.warnings.append(f"Chưa có {cfg.data.splits_file}: không kiểm được rò rỉ giữa các tập")

    stats: dict[str, Any] = {}
    for split in SPLITS:
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
        cls_count: Counter = Counter()
        size_count: Counter = Counter()
        subjects: set[str] = set()
        n_bg = n_box = 0
        for im in imgs:
            subj = subject_of(im.name, dcfg.subject_regex)
            if subj is None:
                rep.errors.append(f"{split}/{im.name}: không xác định được mã người")
            else:
                subjects.add(subj)
                if mapping and mapping.get(subj) != split:
                    rep.errors.append(
                        f"RÒ RỈ: ảnh {split}/{im.name} của người {subj!r} thuộc tập "
                        f"{mapping.get(subj)!r} theo {cfg.data.splits_file}"
                    )
            size = read_image_size(im) if check_images else None
            if check_images and size is None:
                rep.errors.append(f"{split}/{im.name}: ảnh hỏng/không đọc được")
            lp = lbl_dir / f"{im.stem}.txt"
            if not lp.is_file():
                rep.warnings.append(
                    f"{split}/{im.name}: thiếu tệp nhãn (Ultralytics coi là ảnh nền)"
                )
                n_bg += 1
                continue
            text = lp.read_text(encoding="utf-8")
            rows = [ln for ln in text.splitlines() if ln.strip()]
            if not rows:
                n_bg += 1
            seen: set[str] = set()
            boxes: list[tuple[int, tuple[float, float, float, float]]] = []
            for ln_no, row in enumerate(rows, start=1):
                where = f"{split}/{lp.name}:{ln_no}"
                try:
                    c, xyxy_n = yolo_line_to_xyxy(row, 1, 1)
                except ValueError as exc:
                    rep.errors.append(f"{where}: {exc}")
                    continue
                if c >= len(names):
                    rep.errors.append(f"{where}: lớp {c} ngoài phạm vi (có {len(names)} lớp)")
                    continue
                xc, yc, bw, bh = (float(v) for v in row.split()[1:])
                if min(xc, yc, bw, bh) < 0 or xc + bw / 2 > 1 + 1e-6 or yc + bh / 2 > 1 + 1e-6 \
                        or xc - bw / 2 < -1e-6 or yc - bh / 2 < -1e-6:  # fmt: skip
                    rep.errors.append(f"{where}: toạ độ ngoài [0, 1] (nhãn phải chuẩn hóa)")
                    continue
                if bw <= 0 or bh <= 0:
                    rep.errors.append(f"{where}: hộp có chiều rộng/cao bằng 0")
                    continue
                if row in seen:
                    rep.warnings.append(
                        f"{where}: dòng trùng hoàn toàn (Ultralytics sẽ âm thầm xóa)"
                    )
                seen.add(row)
                cls_count[names[c]] += 1
                n_box += 1
                if size is not None:
                    w_px, h_px = bw * size[0], bh * size[1]
                    if min(w_px, h_px) < dcfg.min_box_px:
                        rep.errors.append(
                            f"{where}: hộp {w_px:.1f}x{h_px:.1f}px nhỏ hơn {dcfg.min_box_px}px"
                        )
                    size_count[size_group(w_px * h_px, cfg.eval.detection.size_area_px)] += 1
                    boxes.append((c, (xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2)))
            for i, (ci, bi) in enumerate(boxes):
                for cj, bj in boxes[i + 1 :]:
                    if ci == cj and iou_xyxy(bi, bj) >= dcfg.duplicate_iou:
                        rep.warnings.append(
                            f"{split}/{lp.name}: hai hộp gần trùng (IoU >= {dcfg.duplicate_iou})"
                        )
                        break
        img_stems = {p.stem for p in imgs}
        if lbl_dir.is_dir():
            for lp in sorted(lbl_dir.glob("*.txt")):
                if lp.stem not in img_stems:
                    rep.warnings.append(f"{split}/{lp.name}: tệp nhãn không có ảnh tương ứng")
        stats[split] = {
            "images": len(imgs),
            "boxes": n_box,
            "background": n_bg,
            "subjects": len(subjects),
            "class_counts": {n: cls_count.get(n, 0) for n in names},
            "size_counts": {g: size_count.get(g, 0) for g in SIZE_GROUPS},
        }
    rep.stats["splits"] = stats
    for required in ("train", "val"):
        if stats.get(required, {}).get("images", 0) == 0:
            rep.errors.append(f"Tập {required} rỗng hoặc không có thư mục images/{required}")
    for split_name in ("train", "val"):
        counts = stats.get(split_name, {}).get("class_counts", {})
        missing = [n for n in names if counts and counts.get(n, 0) == 0]
        if missing:
            rep.warnings.append(f"Tập {split_name} không có mẫu nào của lớp: {missing}")
    return rep

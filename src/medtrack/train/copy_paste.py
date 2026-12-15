"""Copy-paste OFFLINE cho vật nhỏ (pill, capsule) dựa trên HỘP, chỉ trên tập train.

Vì sao cần: tham số ``copy_paste`` của Ultralytics không làm gì với nhãn chỉ có hộp (nó cần đa
giác phân đoạn; đã đọc ``CopyPaste.__call__``). Công cụ này cắt các hộp vật nhỏ từ ảnh train, dán
lên ảnh train KHÁC (viền làm mờ dần), thêm hộp vào nhãn và ghi ảnh mới vào ``images/train``.

Hạn chế (cần biết): vá là chữ nhật có cả nền gốc nên có thể tạo vết hình chữ nhật; chỉ dán ở chỗ
không chồng lên hộp đã có. Hãy so sánh có/không dùng trên tập val trước khi tin.

Chống rò rỉ: chỉ đọc và chỉ ghi ``train``; ảnh mới giữ nguyên tiền tố tên ảnh nền nên cùng người
và cùng clip với ảnh nền. Mọi ảnh sinh ra được ghi trong ``copy_paste_manifest.json`` để xóa/sinh
lại được (``clean=True``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.cvat_to_yolo import iou_xyxy, xyxy_to_yolo_line, yolo_line_to_xyxy

MANIFEST = "copy_paste_manifest.json"


@dataclass
class CopyPasteResult:
    """Kết quả sinh ảnh ghép."""

    n_requested: int
    n_created: int = 0
    n_pasted: int = 0
    created: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def feather_alpha(height: int, width: int, feather_px: int) -> np.ndarray:
    """Mặt nạ alpha (H, W) bằng 1 ở giữa và giảm dần về 0 ở mép trong ``feather_px`` pixel."""
    f = max(1, feather_px)
    y = np.minimum(np.arange(height), np.arange(height)[::-1]) + 0.5
    x = np.minimum(np.arange(width), np.arange(width)[::-1]) + 0.5
    return np.clip(np.minimum(y[:, None], x[None, :]) / f, 0.0, 1.0)


def remove_generated(root: Path) -> int:
    """Xóa ảnh/nhãn ghép đã sinh trước đó theo manifest; trả về số ảnh đã xóa."""
    mpath = root / MANIFEST
    if not mpath.is_file():
        return 0
    n = 0
    for name in json.loads(mpath.read_text(encoding="utf-8"))["created"]:
        img = root / "images" / "train" / name
        if img.exists():
            img.unlink()
            n += 1
        (root / "labels" / "train" / f"{Path(name).stem}.txt").unlink(missing_ok=True)
    mpath.unlink()
    return n


def copy_paste_augment(
    root: str | Path,
    cfg: AppConfig,
    n_new: int,
    *,
    classes: tuple[str, ...] = ("pill", "capsule"),
    seed: int | None = None,
    max_pastes: int = 2,
    feather_px: int = 3,
    clean: bool = True,
    placement_tries: int = 30,
    max_overlap_iou: float = 0.05,
) -> CopyPasteResult:
    """Sinh ``n_new`` ảnh ghép trong ``root/images/train`` (và nhãn trong ``labels/train``)."""
    import cv2

    root = Path(root)
    seed = cfg.project.seed if seed is None else seed
    names = [c.value for c in cfg.yolo.classes]
    want = {names.index(c) for c in classes}
    if clean:
        remove_generated(root)
    elif (root / MANIFEST).is_file():
        raise ValueError(f"Đã có {MANIFEST}; dùng clean=True để sinh lại")
    res = CopyPasteResult(n_requested=n_new)
    exts = {e.lower() for e in cfg.yolo_data.image_extensions}
    img_dir, lbl_dir = root / "images" / "train", root / "labels" / "train"
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
    if len(paths) < 2:
        raise ValueError("Cần ít nhất 2 ảnh train để ghép")

    labels: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    bank: list[
        tuple[str, int, tuple[int, int, int, int]]
    ] = []  # (ảnh nguồn, lớp, hộp nguyên pixel)
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            res.warnings.append(f"Không đọc được {p.name}")
            continue
        h, w = im.shape[:2]
        sizes[p.name] = (w, h)
        rows = []
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.is_file():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    c, xyxy = yolo_line_to_xyxy(ln, w, h)
                    rows.append((c, xyxy))
        labels[p.name] = rows
        for c, (x1, y1, x2, y2) in rows:
            if c in want:
                box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
                if box[2] - box[0] >= 3 and box[3] - box[1] >= 3:
                    bank.append((p.name, c, box))
    if not bank:
        raise ValueError(f"Không có vật nào thuộc {classes} ở tập train để cắt")

    rng = np.random.default_rng(seed)
    valid = [p for p in paths if p.name in sizes]
    created: list[str] = []
    for i in range(n_new):
        bg_path = valid[int(rng.integers(len(valid)))]
        bw, bh = sizes[bg_path.name]
        canvas = cv2.imread(str(bg_path))
        existing = [b for _, b in labels[bg_path.name]]
        new_rows = list(labels[bg_path.name])
        pasted = 0
        for _ in range(int(rng.integers(1, max_pastes + 1))):
            src_name, c, (x1, y1, x2, y2) = bank[int(rng.integers(len(bank)))]
            if src_name == bg_path.name:
                continue
            sw, sh = x2 - x1, y2 - y1
            if sw >= bw or sh >= bh:
                continue
            for _try in range(placement_tries):
                nx = int(rng.integers(0, bw - sw + 1))
                ny = int(rng.integers(0, bh - sh + 1))
                cand = (float(nx), float(ny), float(nx + sw), float(ny + sh))
                if all(iou_xyxy(cand, e) <= max_overlap_iou for e in existing):
                    src = cv2.imread(str(img_dir / src_name))
                    patch = src[y1:y2, x1:x2].astype(np.float32)
                    alpha = feather_alpha(sh, sw, feather_px)[..., None]
                    roi = canvas[ny : ny + sh, nx : nx + sw].astype(np.float32)
                    canvas[ny : ny + sh, nx : nx + sw] = (alpha * patch + (1 - alpha) * roi).astype(
                        np.uint8
                    )
                    existing.append(cand)
                    new_rows.append((c, cand))
                    pasted += 1
                    break
        if pasted == 0:
            continue
        name = f"{bg_path.stem}_cp{i:05d}{bg_path.suffix}"
        cv2.imwrite(str(img_dir / name), canvas)
        (lbl_dir / f"{Path(name).stem}.txt").write_text(
            "".join(xyxy_to_yolo_line(c, b, bw, bh) + "\n" for c, b in new_rows), encoding="utf-8"
        )
        created.append(name)
        res.n_pasted += pasted
    res.created, res.n_created = created, len(created)
    if res.n_created < n_new:
        res.warnings.append(f"Chỉ sinh được {res.n_created}/{n_new} ảnh (không tìm được chỗ dán)")
    (root / MANIFEST).write_text(
        json.dumps(
            {"seed": seed, "classes": list(classes), "created": created, "n_pasted": res.n_pasted},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return res

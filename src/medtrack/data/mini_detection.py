"""Dataset mini GIẢ để chạy thử đường ống phát hiện vật thể (chuyển CVAT -> YOLO -> huấn luyện).

Ảnh là các hình tròn/chữ nhật vẽ trên nền nhiễu, KHÔNG phải ảnh thật. Bất kỳ mô hình nào học trên
dữ liệu này, hay số liệu nào tính từ nó, đều không nói gì về hiệu năng thật.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.cvat_to_yolo import write_cvat_xml

_BANNER = (
    "DATASET MINI GIẢ của medtrack: hình vẽ đơn giản để kiểm thử đường ống.\n"
    "Không phản ánh bất kỳ hiệu năng thật nào; không dùng để huấn luyện mô hình triển khai.\n"
)

Box = tuple[float, float, float, float]


def _place(
    rng: np.random.Generator, size: tuple[int, int], half: tuple[float, float], taken: list[Box]
):
    """Chọn tâm ngẫu nhiên sao cho hộp nằm trong ảnh và không chồng lên hộp đã có."""
    w, h = size
    for _ in range(50):
        cx = rng.uniform(half[0] + 2, w - half[0] - 2)
        cy = rng.uniform(half[1] + 2, h - half[1] - 2)
        box = (cx - half[0], cy - half[1], cx + half[0], cy + half[1])
        if all(box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3] for t in taken):
            return box
    return None


def make_mini_dataset(
    out_dir: str | Path,
    cfg: AppConfig,
    n_subjects: int = 6,
    images_per_subject: int = 3,
    seed: int = 0,
    size: tuple[int, int] = (320, 240),
    subject_offset: int = 0,
) -> tuple[Path, Path, int]:
    """Sinh ảnh giả + ``annotations.xml`` (CVAT for images 1.1).

    Tên ảnh ``subj_XXX_S1_00_fNNNNNN.png`` để regex mã người/clip của cấu hình hoạt động. Có cả
    ảnh nền (không vật nào) và vật nhỏ (pill, thuộc nhóm ``small``).

    Args:
        subject_offset: số bắt đầu của mã người (để sinh người MỚI cho vòng sau).

    Returns:
        (thư mục ảnh, đường dẫn XML, tổng số hộp).
    """
    import cv2

    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    entries: list[tuple[str, int, int, list[tuple[str, Box]]]] = []
    n_boxes = 0
    for s in range(n_subjects):
        for k in range(images_per_subject):
            name = f"subj_{s + subject_offset:03d}_S1_00_f{k:06d}.png"
            frame = rng.integers(20, 60, size=(size[1], size[0], 3), dtype=np.uint8)
            boxes: list[tuple[str, Box]] = []
            taken: list[Box] = []
            empty = rng.random() < 0.1
            plan: list[tuple[str, tuple[float, float], tuple[int, int, int]]] = []
            if not empty:
                if rng.random() < 0.7:
                    r = float(rng.uniform(26, 38))
                    plan.append(("cup", (r, r), (200, 120, 40)))
                for _ in range(int(rng.integers(1, 3)) if rng.random() < 0.8 else 0):
                    r = float(rng.uniform(5, 9))
                    plan.append(("pill", (r, r), (240, 240, 240)))
                if rng.random() < 0.5:
                    plan.append(("blister_pack", (28.0, 18.0), (150, 150, 150)))
            for label, half, color in plan:
                box = _place(rng, size, half, taken)
                if box is None:
                    continue
                taken.append(box)
                boxes.append((label, box))
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                if label == "blister_pack":
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                else:
                    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), int(half[0]), color, -1)
            cv2.imwrite(str(img_dir / name), frame)
            entries.append((name, size[0], size[1], boxes))
            n_boxes += len(boxes)
    xml_path = out / "annotations.xml"
    write_cvat_xml(xml_path, entries, [c.value for c in cfg.yolo.classes], task_name="mini-fake")
    (out / "README_FAKE.txt").write_text(_BANNER, encoding="utf-8")
    return img_dir, xml_path, n_boxes

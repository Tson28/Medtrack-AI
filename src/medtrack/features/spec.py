"""Đặc tả đặc trưng khung hình: nguồn sự thật duy nhất cho tên, thứ tự và tài liệu.

`FEATURE_SPEC.md` được SINH từ module này (`make feature-spec`); test kiểm tra hai bên
không lệch nhau. Muốn đổi đặc trưng thì sửa ở đây rồi sinh lại tài liệu.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GROUPS: tuple[str, ...] = ("yolo", "face", "hand", "pose")
MASK_NAMES: tuple[str, ...] = tuple(f"{g}_ok" for g in GROUPS)

# Đối tượng YOLO sau khi gộp lớp: (tên nhóm, mô tả các lớp gộp)
_YOLO_OBJECTS: tuple[tuple[str, str], ...] = (
    ("pill", "pill, capsule"),
    ("cup", "cup"),
    ("container", "blister_pack, pill_bottle"),
)


@dataclass(frozen=True)
class FeatureDef:
    """Một chiều đặc trưng.

    Attributes:
        name: tên duy nhất.
        group: một trong GROUPS.
        unit: đơn vị ("IOD" = khoảng cách hai mắt, tính bằng pixel trên cùng khung).
        compute: cách tính.
        missing: giá trị / hành vi khi thiếu dữ liệu.
        needs_mouth_ref: True nếu cần tâm miệng và IOD từ nhóm face.
        flip_sign: -1 nếu đảo dấu khi lật ảnh trái/phải (augmentation), ngược lại +1.
    """

    name: str
    group: str
    unit: str
    compute: str
    missing: str
    needs_mouth_ref: bool = False
    flip_sign: int = 1


def _yolo_defs() -> list[FeatureDef]:
    defs: list[FeatureDef] = []
    for obj, classes in _YOLO_OBJECTS:
        ref_missing = (
            "0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); "
            "yolo_ok = 0 → giữ-suy-giảm rồi 0"
        )
        defs += [
            FeatureDef(
                f"{obj}_conf",
                "yolo",
                "0-1",
                f"Độ tin cậy lớn nhất trong các lớp [{classes}] của YOLO trên khung",
                "Không phát hiện → 0 (conf = 0 chính là chỉ báo vắng mặt); "
                "yolo_ok = 0 → giữ-suy-giảm rồi 0",
            ),
            FeatureDef(
                f"{obj}_dx",
                "yolo",
                "IOD",
                f"(x tâm hộp {obj} − x tâm miệng) / IOD; dương = sang phải ảnh",
                ref_missing,
                needs_mouth_ref=True,
                flip_sign=-1,
            ),
            FeatureDef(
                f"{obj}_dy",
                "yolo",
                "IOD",
                f"(y tâm hộp {obj} − y tâm miệng) / IOD; dương = xuống dưới ảnh",
                ref_missing,
                needs_mouth_ref=True,
            ),
            FeatureDef(
                f"{obj}_dist",
                "yolo",
                "IOD",
                f"sqrt({obj}_dx² + {obj}_dy²)",
                ref_missing,
                needs_mouth_ref=True,
            ),
        ]
    return defs


_FACE_MISSING = "face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0"
_HAND_MISSING = "hand_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0"
_HAND_REF_MISSING = "0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0)"
_POSE_MISSING = "pose_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0"

FEATURES: tuple[FeatureDef, ...] = (
    *_yolo_defs(),
    # --- face ---
    FeatureDef(
        "mar",
        "face",
        "-",
        "MAR = |y13 − y14| / |x78 − x308| (Face Mesh: môi trong trên/dưới, hai khóe miệng)",
        _FACE_MISSING,
    ),
    FeatureDef(
        "head_pitch",
        "face",
        "độ",
        "Góc gật đầu (độ), phân rã Euler (YXZ) của ma trận biến đổi khuôn mặt "
        "`facial_transformation_matrixes` của FaceLandmarker, nhân "
        "`features.head_pose_sign.pitch`. "
        "Quy ước dấu CHƯA kiểm với video thật",
        _FACE_MISSING,
    ),
    FeatureDef(
        "head_yaw",
        "face",
        "độ",
        "Góc xoay đầu (độ), cùng nguồn với head_pitch, nhân `features.head_pose_sign.yaw`. "
        "Quy ước dấu CHƯA kiểm với video thật",
        _FACE_MISSING,
        flip_sign=-1,
    ),
    FeatureDef(
        "chin_vy",
        "face",
        "IOD/s",
        "(y152_t − y152_{t−1}) · fps / IOD; dương = cằm đi xuống; khung đầu tiên hoặc khi mặt vừa "
        "xuất hiện lại = 0",
        _FACE_MISSING,
    ),
    FeatureDef(
        "eye_dist_rel",
        "face",
        "tỉ lệ chiều cao ảnh",
        "|p33 − p263| / chiều cao ảnh; thay cho khoảng cách tới camera",
        _FACE_MISSING,
    ),
    # --- hand (tay được chọn = tay có cổ tay gần tâm miệng nhất) ---
    FeatureDef(
        "hand_index_mouth_dist",
        "hand",
        "IOD",
        "|p8 − tâm miệng| / IOD (đầu ngón trỏ)",
        _HAND_REF_MISSING,
        needs_mouth_ref=True,
    ),
    FeatureDef(
        "hand_thumb_mouth_dist",
        "hand",
        "IOD",
        "|p4 − tâm miệng| / IOD (đầu ngón cái)",
        _HAND_REF_MISSING,
        needs_mouth_ref=True,
    ),
    FeatureDef(
        "hand_wrist_mouth_dist",
        "hand",
        "IOD",
        "|p0 − tâm miệng| / IOD (cổ tay)",
        _HAND_REF_MISSING,
        needs_mouth_ref=True,
    ),
    FeatureDef(
        "hand_wrist_speed",
        "hand",
        "IOD/s",
        "min |p0_t − p0_prev| · fps / IOD, lấy trên các cổ tay của khung trước (tránh nhảy khi "
        "đổi tay được chọn); không có cổ tay khung trước (tay vừa xuất hiện) = 0",
        _HAND_REF_MISSING,
        needs_mouth_ref=True,
    ),
    FeatureDef(
        "hand_pinch_dist",
        "hand",
        "IOD",
        "|p4 − p8| / IOD (khoảng cách kẹp ngón cái - ngón trỏ)",
        _HAND_REF_MISSING,
        needs_mouth_ref=True,
    ),
    FeatureDef(
        "hand_openness",
        "hand",
        "-",
        "trung bình |p_i − p0| với i ∈ {4, 8, 12, 16, 20}, chia cho |p9 − p0| (độ mở bàn tay)",
        _HAND_MISSING,
    ),
    # --- pose ---
    FeatureDef(
        "pose_head_tilt",
        "pose",
        "độ",
        "Góc giữa vectơ (trung điểm vai 11,12 → mũi 0) và phương thẳng đứng trên ảnh 2D; "
        "có dấu theo chiều trái-phải. Chỉ phản ánh nghiêng bên; ngả ra sau dựa vào head_pitch",
        _POSE_MISSING,
        flip_sign=-1,
    ),
    FeatureDef(
        "pose_elbow_angle",
        "pose",
        "độ",
        "Góc tại khuỷu (vai-khuỷu-cổ tay) của tay có cổ tay gần miệng hơn, chọn theo tâm miệng "
        "của chính Pose (trung điểm 9, 10) nên không phụ thuộc mặt: (11,13,15) hoặc (12,14,16)",
        _POSE_MISSING,
    ),
    FeatureDef(
        "pose_wrist_dx",
        "pose",
        "IOD",
        "(x cổ tay pose − x tâm miệng) / IOD của tay gần miệng hơn; dự phòng khi Hand mất",
        "0 nếu pose_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0)",
        needs_mouth_ref=True,
        flip_sign=-1,
    ),
    FeatureDef(
        "pose_wrist_dy",
        "pose",
        "IOD",
        "(y cổ tay pose − y tâm miệng) / IOD; dương = xuống dưới ảnh",
        "0 nếu pose_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0)",
        needs_mouth_ref=True,
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}
NUM_FEATURES: int = len(FEATURES)
NUM_MASKS: int = len(GROUPS)
NUM_INPUT_DIMS: int = NUM_FEATURES + NUM_MASKS


def _group_slices() -> dict[str, slice]:
    slices: dict[str, slice] = {}
    for g in GROUPS:
        idx = [i for i, f in enumerate(FEATURES) if f.group == g]
        if not idx or idx != list(range(idx[0], idx[-1] + 1)):
            raise ValueError(f"Nhóm {g!r} phải gồm các chiều liền kề")
        slices[g] = slice(idx[0], idx[-1] + 1)
    return slices


GROUP_SLICES: dict[str, slice] = _group_slices()
MOUTH_REF_IDX: np.ndarray = np.array(
    [i for i, f in enumerate(FEATURES) if f.needs_mouth_ref], dtype=np.int64
)
FLIP_SIGN: np.ndarray = np.array([f.flip_sign for f in FEATURES], dtype=np.float32)

if len(set(FEATURE_NAMES)) != NUM_FEATURES:
    raise ValueError("Tên đặc trưng bị trùng")


def count_mask_violations(features: np.ndarray, masks: np.ndarray) -> int:
    """Đếm số (khung, nhóm) vi phạm quy tắc: mask = 0 nhưng đặc trưng của nhóm khác 0.

    Args:
        features: mảng (..., NUM_FEATURES).
        masks: mảng (..., NUM_MASKS) giá trị 0/1.
    """
    violations = 0
    for gi, g in enumerate(GROUPS):
        off = masks[..., gi] == 0
        nonzero = np.any(features[..., GROUP_SLICES[g]] != 0, axis=-1)
        violations += int(np.count_nonzero(off & nonzero))
    return violations


def _esc(text: str) -> str:
    """Escape ký tự | để không vỡ cột bảng markdown."""
    return text.replace("|", "\\|")


def render_markdown() -> str:
    """Sinh nội dung FEATURE_SPEC.md từ đặc tả trong mã."""
    lines = [
        "# FEATURE_SPEC — đặc trưng mỗi khung hình",
        "",
        "> Tệp này được SINH từ `src/medtrack/features/spec.py` bằng `make feature-spec`. "
        "Không sửa tay.",
        "",
        "## 1. Tổng quan",
        "",
        f"- {NUM_FEATURES} chiều đặc trưng + {NUM_MASKS} cờ mask = **{NUM_INPUT_DIMS}** chiều "
        "đầu vào cho mỗi khung (thứ tự: đặc trưng theo bảng dưới, rồi các mask).",
        "- Tần số lấy mẫu mặc định 20 FPS; cửa sổ 50 khung (2,5 s), bước 10 khung (0,5 s).",
        "- Hệ tọa độ ảnh: x tăng sang phải, y tăng xuống dưới. Mọi khoảng cách/vận tốc chuẩn hóa "
        "theo **IOD** = |p33 − p263| (khoảng cách hai khóe mắt ngoài, pixel) để không phụ thuộc "
        "khoảng cách tới camera.",
        "- Tâm miệng = trung bình các điểm mốc Face Mesh 13, 14, 78, 308.",
        "- Tay được chọn = tay có cổ tay (điểm 0) gần tâm miệng nhất (khi không có tham chiếu "
        "miệng thì lấy tay có điểm tin cậy cao nhất); vì vậy không có đặc trưng riêng cho tay "
        "trái/phải.",
        "- Đặc trưng YOLO chỉ dùng các lớp đã gộp pill/capsule, cup, blister_pack/pill_bottle; "
        "spoon, straw, hand được bỏ qua ở bản này.",
        "- Tọa độ tính bằng pixel của chính khung đưa vào (điểm mốc chuẩn hóa nhân với "
        "(rộng, cao)) nên MAR không bị méo theo tỉ lệ khung hình.",
        "- Vận tốc = chênh lệch giữa hai khung được lấy mẫu liên tiếp × fps lấy mẫu danh định.",
        "- Mọi chiều đều hữu hạn (không NaN/Inf).",
        "",
        "## 2. Bảng đặc trưng",
        "",
        "| # | Tên | Nhóm | Đơn vị | Cách tính | Giá trị khi thiếu |",
        "|---|-----|------|--------|-----------|-------------------|",
    ]
    for i, f in enumerate(FEATURES):
        cells = [_esc(c) for c in (f.unit, f.compute, f.missing)]
        lines.append(f"| {i} | `{f.name}` | {f.group} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines += [
        "",
        "## 3. Cờ mask",
        "",
        "| # | Tên | Ý nghĩa |",
        "|---|-----|---------|",
        f"| {NUM_FEATURES} | `yolo_ok` | 1 nếu YOLO chạy được trên khung (không phát hiện được "
        "vật nào vẫn là 1) |",
        f"| {NUM_FEATURES + 1} | `face_ok` | 1 nếu FaceLandmarker thấy mặt |",
        f"| {NUM_FEATURES + 2} | `hand_ok` | 1 nếu HandLandmarker thấy ít nhất một bàn tay |",
        f"| {NUM_FEATURES + 3} | `pose_ok` | 1 nếu PoseLandmarker thấy người |",
        "",
        "## 4. Quy tắc khi thiếu dữ liệu",
        "",
        "1. **Giữ-suy-giảm**: khi một nhóm mất, giữ giá trị hợp lệ gần nhất tối đa "
        "`features.hold_max_sec` (mặc định 0,5 s) với trọng số giảm tuyến tính "
        "`1 − tuổi/hold`. Trong thời gian giữ, mask = 1.",
        "2. Hết thời gian giữ: đặt **toàn bộ nhóm về 0 và mask = 0**. Bất biến: "
        "`mask = 0 ⇒ mọi đặc trưng của nhóm = 0` (kiểm bằng `count_mask_violations`).",
        "3. Tuyệt đối không điền 0 mà không có chỉ báo: với đặc trưng vật thể, `conf = 0` là "
        "chỉ báo vắng mặt; với đặc trưng nhóm, đó là mask.",
        "4. **Phụ thuộc tham chiếu mặt**: các đặc trưng đánh dấu ở mục 5 cần tâm miệng và "
        "IOD từ nhóm face. Trong thời gian giữ, chúng được tính theo tham chiếu mặt được giữ "
        "(không suy giảm). Khi `face_ok = 0` (sau thời gian giữ) chúng bị đặt về 0 dù nhóm "
        "chứa chúng vẫn có mask = 1; mô hình phân biệt được nhờ `face_ok = 0` cùng khung.",
        "5. Không bao giờ dùng NaN làm giá trị thiếu.",
        "",
        "## 5. Đặc trưng cần tham chiếu mặt (tâm miệng / IOD)",
        "",
        ", ".join(f"`{FEATURES[i].name}`" for i in MOUTH_REF_IDX) + ".",
        "",
        "## 6. Augmentation lật trái/phải",
        "",
        "Khi lật ảnh theo chiều ngang, đảo dấu các đặc trưng: "
        + ", ".join(f"`{f.name}`" for f in FEATURES if f.flip_sign < 0)
        + ". Do không có đặc trưng riêng từng bàn tay nên không cần hoán đổi tay trái/phải.",
        "",
        "## 7. Ngoài vector khung",
        "",
        "Đặc trưng dẫn xuất theo cửa sổ (năng lượng chuyển động cằm/cổ, tỉ lệ khung có "
        "`pill_conf` > ngưỡng) tính ở `features/windowing.py` (GĐ 2), không thuộc vector này.",
        "",
        "## 8. Chưa xác nhận",
        "",
        "- Quy ước dấu của `head_pitch`, `head_yaw` (lấy từ ma trận biến đổi khuôn mặt) chưa "
        "kiểm với video thật; đổi dấu bằng `features.head_pose_sign` trong cấu hình.",
        "- Chỉ số điểm mốc Pose/Hand ngoài danh sách trong đặc tả đề tài (Hand 9, 12, 16, 20; "
        "Pose 0, 9, 10, 11-16; Face-Mesh không dùng thêm điểm nào) lấy từ sơ đồ MediaPipe chuẩn, "
        "chưa đối chiếu với mô hình thật.",
        "- Dấu hiệu nhăn mặt (grimace) không suy ra được từ các đặc trưng trên; hiện chỉ "
        "dựa vào VLM.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render_markdown())

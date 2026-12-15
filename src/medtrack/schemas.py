"""Lược đồ dữ liệu dùng chung: Detection, FrameFeatures, WindowBatch, SessionEvent, VLMResult.

Hệ thống chỉ ƯỚC LƯỢNG xác suất; mọi chuỗi mô tả cho người dùng dùng cách diễn đạt «ước lượng».
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtrack.features.spec import (
    GROUP_SLICES,
    GROUPS,
    NUM_FEATURES,
    NUM_INPUT_DIMS,
    NUM_MASKS,
    count_mask_violations,
)

# --------------------------------------------------------------------------- enums


class YoloClass(StrEnum):
    """Lớp của bộ phát hiện YOLO."""

    PILL = "pill"
    CAPSULE = "capsule"
    BLISTER_PACK = "blister_pack"
    PILL_BOTTLE = "pill_bottle"
    CUP = "cup"
    SPOON = "spoon"
    STRAW = "straw"
    HAND = "hand"


class Action(StrEnum):
    """Nhãn hành động của TCN (thứ tự = chỉ số lớp)."""

    PICK_PILL = "pick_pill"
    PILL_TO_MOUTH = "pill_to_mouth"
    DRINK_WATER = "drink_water"
    SWALLOW = "swallow"
    COUGH = "cough"
    SPIT_OUT = "spit_out"
    OPEN_MOUTH_CHECK = "open_mouth_check"
    IDLE = "idle"


class Outcome(StrEnum):
    """Kết luận cấp phiên (đều là ước lượng)."""

    TAKEN = "TAKEN"
    MISSED = "MISSED"
    SUSPECTED_NOT_SWALLOWED = "SUSPECTED_NOT_SWALLOWED"
    DIFFICULTY_SWALLOWING = "DIFFICULTY_SWALLOWING"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class DifficultyFlag(StrEnum):
    """Cờ dấu hiệu khó nuốt (độc lập với Outcome)."""

    MULTIPLE_SIPS = "multiple_sips"
    LONG_DURATION = "long_duration"
    COUGH = "cough"
    GRIMACE = "grimace"
    CHEWING = "chewing"
    SPIT_OUT = "spit_out"
    RETRY = "retry"


class FSMState(StrEnum):
    """Trạng thái của máy trạng thái (GĐ 4)."""

    IDLE = "IDLE"
    PREPARING = "PREPARING"
    PILL_IN_HAND = "PILL_IN_HAND"
    HAND_TO_MOUTH = "HAND_TO_MOUTH"
    PILL_DISAPPEARED = "PILL_DISAPPEARED"
    DRINKING = "DRINKING"
    SWALLOW_PHASE = "SWALLOW_PHASE"
    VERIFIED = "VERIFIED"


ACTION_LABELS: tuple[str, ...] = tuple(a.value for a in Action)
ACTION_INDEX: dict[str, int] = {a.value: i for i, a in enumerate(Action)}
NUM_ACTIONS: int = len(Action)

#: Nhãn thật (do người gán) hợp lệ ở cấp phiên. NEEDS_REVIEW chỉ là đầu ra của hệ thống.
GROUND_TRUTH_OUTCOMES: frozenset[str] = frozenset(
    {
        Outcome.TAKEN.value,
        Outcome.MISSED.value,
        Outcome.SUSPECTED_NOT_SWALLOWED.value,
        Outcome.DIFFICULTY_SWALLOWING.value,
    }
)

OUTCOME_TEXT_VI: dict[Outcome, str] = {
    Outcome.TAKEN: "ước lượng đã uống thuốc",
    Outcome.MISSED: "ước lượng đã bỏ lỡ liều",
    Outcome.SUSPECTED_NOT_SWALLOWED: "ước lượng có thể chưa nuốt thuốc",
    Outcome.DIFFICULTY_SWALLOWING: "ước lượng có dấu hiệu khó nuốt",
    Outcome.NEEDS_REVIEW: "ước lượng chưa đủ tin cậy: bằng chứng mâu thuẫn, cần người xem xét",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- Detection


class Detection(_Strict):
    """Một phát hiện của YOLO, tọa độ pixel xyxy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cls: YoloClass
    conf: float = Field(ge=0.0, le=1.0)
    xyxy: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _check_box(self) -> Detection:
        x1, y1, x2, y2 = self.xyxy
        if not all(math.isfinite(v) for v in self.xyxy):
            raise ValueError("xyxy phải hữu hạn")
        if x2 < x1 or y2 < y1:
            raise ValueError("xyxy phải thỏa x2 >= x1 và y2 >= y1")
        return self

    @property
    def center(self) -> tuple[float, float]:
        """Tâm hộp (cx, cy)."""
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# --------------------------------------------------------------------------- FrameFeatures


class FrameFeatures(_Strict):
    """Vector đặc trưng của một khung: NUM_FEATURES giá trị + NUM_MASKS cờ mask."""

    frame_idx: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    values: list[float]
    mask: list[int]

    @model_validator(mode="after")
    def _check(self) -> FrameFeatures:
        if len(self.values) != NUM_FEATURES:
            raise ValueError(f"values phải có {NUM_FEATURES} phần tử")
        if len(self.mask) != NUM_MASKS or any(m not in (0, 1) for m in self.mask):
            raise ValueError(f"mask phải gồm {NUM_MASKS} giá trị 0/1")
        if not all(math.isfinite(v) for v in self.values):
            raise ValueError("values không được chứa NaN/Inf")
        for gi, g in enumerate(GROUPS):
            if self.mask[gi] == 0 and any(v != 0.0 for v in self.values[GROUP_SLICES[g]]):
                raise ValueError(f"Nhóm {g}: mask = 0 thì mọi đặc trưng của nhóm phải bằng 0")
        return self

    def to_vector(self) -> np.ndarray:
        """Vector float32 độ dài NUM_INPUT_DIMS: đặc trưng rồi mask."""
        return np.asarray([*self.values, *self.mask], dtype=np.float32)


# --------------------------------------------------------------------------- WindowBatch


class WindowBatch(BaseModel):
    """Lô cửa sổ cho TCN: x có dạng (B, T, NUM_INPUT_DIMS), y là nhãn hành động (B,).

    Trường tùy chọn: ``derived`` (B, D) đặc trưng dẫn xuất theo cửa sổ với tên ``derived_names``;
    ``purity`` (B,) tỉ lệ nhãn đa số trong cửa sổ; ``noisy`` (B,) cờ nhãn nhiễu ở biên.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    x: np.ndarray
    y: np.ndarray | None = None
    clip_ids: list[str]
    subject_ids: list[str]
    start_frames: np.ndarray
    derived: np.ndarray | None = None
    derived_names: list[str] = Field(default_factory=list)
    purity: np.ndarray | None = None
    noisy: np.ndarray | None = None

    @field_validator("x", mode="before")
    @classmethod
    def _to_float32(cls, v: object) -> np.ndarray:
        return np.asarray(v, dtype=np.float32)

    @field_validator("start_frames", mode="before")
    @classmethod
    def _to_int64(cls, v: object) -> np.ndarray:
        return np.asarray(v, dtype=np.int64)

    @model_validator(mode="after")
    def _check(self) -> WindowBatch:
        if self.x.ndim != 3 or self.x.shape[2] != NUM_INPUT_DIMS:
            raise ValueError(f"x phải có dạng (B, T, {NUM_INPUT_DIMS}), nhận {self.x.shape}")
        b = self.x.shape[0]
        if not np.isfinite(self.x).all():
            raise ValueError("x không được chứa NaN/Inf")
        feats, masks = self.x[..., :NUM_FEATURES], self.x[..., NUM_FEATURES:]
        if not np.isin(masks, (0.0, 1.0)).all():
            raise ValueError("Các cột mask phải là 0/1")
        if count_mask_violations(feats, masks) > 0:
            raise ValueError("Có nhóm mask = 0 nhưng đặc trưng khác 0")
        if len(self.clip_ids) != b or len(self.subject_ids) != b or len(self.start_frames) != b:
            raise ValueError("clip_ids, subject_ids, start_frames phải có độ dài B")
        if self.derived is not None:
            if self.derived.shape != (b, len(self.derived_names)):
                raise ValueError("derived phải có dạng (B, len(derived_names))")
            if not np.isfinite(self.derived).all():
                raise ValueError("derived không được chứa NaN/Inf")
        for name in ("purity", "noisy"):
            arr = getattr(self, name)
            if arr is not None and arr.shape != (b,):
                raise ValueError(f"{name} phải có dạng (B,)")
        if self.y is not None:
            if self.y.shape != (b,):
                raise ValueError("y phải có dạng (B,)")
            if len(self.y) and (self.y.min() < 0 or self.y.max() >= NUM_ACTIONS):
                raise ValueError(f"y phải nằm trong [0, {NUM_ACTIONS})")
        return self

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def features(self) -> np.ndarray:
        """Phần đặc trưng (B, T, NUM_FEATURES)."""
        return self.x[..., :NUM_FEATURES]

    @property
    def masks(self) -> np.ndarray:
        """Phần mask (B, T, NUM_MASKS)."""
        return self.x[..., NUM_FEATURES:]


# --------------------------------------------------------------------------- SessionEvent


class EvidenceItem(_Strict):
    """Một mẩu bằng chứng: khung / thời điểm và loại."""

    frame_idx: int | None = Field(default=None, ge=0)
    timestamp_sec: float = Field(ge=0.0)
    kind: str = Field(min_length=1)
    note: str | None = None


class SessionEvent(_Strict):
    """Sự kiện cấp phiên xuất ra JSON."""

    session_id: str = Field(min_length=1)
    timestamp_start: datetime
    timestamp_end: datetime
    outcome: Outcome
    probabilities: dict[Outcome, float]
    difficulty_flags: list[DifficultyFlag] = Field(default_factory=list)
    num_sips: int = Field(ge=0)
    time_to_complete_sec: float | None = Field(default=None, ge=0.0)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    used_vlm: bool = False
    needs_review: bool = False
    model_versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> SessionEvent:
        if self.timestamp_end < self.timestamp_start:
            raise ValueError("timestamp_end phải >= timestamp_start")
        if not self.probabilities:
            raise ValueError("probabilities không được rỗng")
        if any(not (0.0 <= p <= 1.0) for p in self.probabilities.values()):
            raise ValueError("Mỗi xác suất phải trong [0, 1]")
        if abs(sum(self.probabilities.values()) - 1.0) > 1e-3:
            raise ValueError("Tổng xác suất phải bằng 1 (sai số 1e-3)")
        if len(set(self.difficulty_flags)) != len(self.difficulty_flags):
            raise ValueError("difficulty_flags không được trùng")
        if self.needs_review != (self.outcome == Outcome.NEEDS_REVIEW):
            raise ValueError("needs_review phải đúng khi và chỉ khi outcome = NEEDS_REVIEW")
        return self

    def describe(self) -> str:
        """Chuỗi hiển thị bằng tiếng Việt, luôn dùng cách diễn đạt «ước lượng»."""
        text = f"[{self.session_id}] Kết quả {OUTCOME_TEXT_VI[self.outcome]}"
        p = self.probabilities.get(self.outcome)
        if p is not None:
            text += f" (xác suất ước lượng {p:.0%})"
        if self.difficulty_flags:
            text += "; dấu hiệu khó nuốt (ước lượng): " + ", ".join(
                f.value for f in self.difficulty_flags
            )
        return text


# --------------------------------------------------------------------------- VLMResult


class VLMResult(_Strict):
    """Đầu ra bắt buộc của VLM (kiểm schema; sai thì thử lại, tối đa theo cấu hình)."""

    pill_taken: bool
    water_drunk: bool
    difficulty_signs: list[DifficultyFlag] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=200)

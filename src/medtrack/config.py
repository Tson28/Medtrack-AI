"""Cấu hình toàn hệ thống: mô hình pydantic + bộ nạp YAML.

Mọi ngưỡng và siêu tham số nằm trong ``configs/*.yaml``. Mô hình cấu hình dùng
``extra="forbid"`` nên khóa gõ sai bị từ chối ngay thay vì bị bỏ qua âm thầm. Khóa API
KHÔNG nằm trong cấu hình; chỉ có TÊN biến môi trường chứa khóa.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtrack.schemas import NUM_ACTIONS, FSMState, Outcome, YoloClass


class ConfigError(ValueError):
    """Lỗi đọc cấu hình (thiếu tệp, YAML sai dạng, xung đột khóa)."""


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- chung


class ProjectConfig(_Cfg):
    """Thông số chung của một lần chạy."""

    seed: int = 42
    results_dir: str = "results"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class PrivacyConfig(_Cfg):
    """Quyền riêng tư: mặc định chạy cục bộ, không lưu video thô."""

    save_raw_video: bool = False
    save_evidence_images: bool = False


class VideoConfig(_Cfg):
    """Lấy mẫu khung hình."""

    fps: float = Field(20.0, gt=0)
    max_frames: int | None = Field(None, gt=0)
    assume_native_fps: float = Field(30.0, gt=0)  # dùng khi tệp video không khai báo FPS


# --------------------------------------------------------------------------- nhận thức


class TilingConfig(_Cfg):
    """Chia ô kiểu SAHI cho vật nhỏ."""

    enabled: bool = False
    slice_size: int = Field(640, ge=64)
    overlap_ratio: float = Field(0.2, ge=0.0, lt=1.0)
    include_full_frame: bool = True  # thêm một lượt suy luận trên toàn khung (như SAHI)


class YoloConfig(_Cfg):
    """Bộ phát hiện YOLO. Tên trọng số CHƯA xác minh (kiểm tra ở GĐ 7)."""

    weights: str = "yolo26n.pt"
    imgsz: Literal[640, 960, 1280] = 640
    conf: float = Field(0.25, ge=0.0, le=1.0)
    iou: float = Field(0.5, ge=0.0, le=1.0)
    device: str = "cpu"
    batch_size: int = Field(8, ge=1)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    classes: list[YoloClass] = Field(default_factory=lambda: list(YoloClass))
    groups: dict[str, list[YoloClass]] = Field(
        default_factory=lambda: {
            "pill": [YoloClass.PILL, YoloClass.CAPSULE],
            "cup": [YoloClass.CUP],
            "container": [YoloClass.BLISTER_PACK, YoloClass.PILL_BOTTLE],
        }
    )

    @field_validator("groups")
    @classmethod
    def _check_groups(cls, v: dict[str, list[YoloClass]]) -> dict[str, list[YoloClass]]:
        if set(v) != {"pill", "cup", "container"}:
            raise ValueError("groups phải có đúng các khóa pill, cup, container")
        return v


class MediaPipeConfig(_Cfg):
    """MediaPipe Tasks. Đường dẫn mô hình .task cần xác minh ở GĐ 7."""

    face_model_path: str = "models/face_landmarker.task"
    hand_model_path: str = "models/hand_landmarker.task"
    pose_model_path: str = "models/pose_landmarker_full.task"
    num_hands: int = Field(2, ge=1, le=2)
    min_detection_conf: float = Field(0.5, ge=0.0, le=1.0)
    min_presence_conf: float = Field(0.5, ge=0.0, le=1.0)
    min_tracking_conf: float = Field(0.5, ge=0.0, le=1.0)


# --------------------------------------------------------------------------- đặc trưng


class HeadPoseSign(_Cfg):
    """Dấu (+1/-1) áp lên góc đầu suy ra từ ma trận khuôn mặt; chỉnh khi kiểm với video thật."""

    pitch: float = 1.0
    yaw: float = 1.0

    @field_validator("pitch", "yaw")
    @classmethod
    def _unit(cls, v: float) -> float:
        if abs(v) != 1.0:
            raise ValueError("phải là +1 hoặc -1")
        return v


class FeaturesConfig(_Cfg):
    """Tính đặc trưng khung và xử lý dữ liệu thiếu (xem FEATURE_SPEC.md mục 4)."""

    hold_max_sec: float = Field(0.5, ge=0.0)
    decay: Literal["linear"] = "linear"
    pose_min_visibility: float = Field(0.5, ge=0.0, le=1.0)
    min_iod_px: float = Field(4.0, gt=0.0)  # IOD nhỏ hơn thì coi như mất mặt
    min_mouth_width_px: float = Field(1.0, gt=0.0)  # mẫu số của MAR
    head_pose_sign: HeadPoseSign = Field(default_factory=HeadPoseSign)


class WindowingConfig(_Cfg):
    """Cửa sổ trượt: 50 khung (2,5 s) bước 10 khung (0,5 s) ở 20 FPS."""

    size_frames: int = Field(50, ge=2)
    stride_frames: int = Field(10, ge=1)
    pill_conf_threshold: float = Field(0.5, ge=0.0, le=1.0)
    min_majority_ratio: float = Field(0.6, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> WindowingConfig:
        if self.stride_frames > self.size_frames:
            raise ValueError("stride_frames không được lớn hơn size_frames")
        return self


# --------------------------------------------------------------------------- mô hình


class TCNAugmentConfig(_Cfg):
    """Augmentation chuỗi cho TCN."""

    time_warp_max: float = Field(0.1, ge=0.0, lt=1.0)
    noise_std: float = Field(0.02, ge=0.0)
    group_dropout_prob: float = Field(0.1, ge=0.0, le=1.0)
    flip_prob: float = Field(0.5, ge=0.0, le=1.0)


class TCNConfig(_Cfg):
    """TCN nhân quả giãn."""

    n_blocks: int = Field(4, ge=1)
    channels: int = Field(64, ge=1)
    kernel_size: int = Field(3, ge=2)
    dilations: list[int] = Field(default_factory=lambda: [1, 2, 4, 8])
    dropout: float = Field(0.2, ge=0.0, lt=1.0)
    norm_groups: int = Field(8, ge=1)
    num_classes: int = NUM_ACTIONS
    loss: Literal["ce_weighted", "focal"] = "ce_weighted"
    focal_gamma: float = Field(2.0, ge=0.0)
    class_weighting: Literal["inverse_freq", "none"] = "inverse_freq"
    lr: float = Field(1e-3, gt=0.0)
    weight_decay: float = Field(1e-4, ge=0.0)
    batch_size: int = Field(64, ge=1)
    max_epochs: int = Field(100, ge=1)
    early_stopping_patience: int = Field(10, ge=1)
    drop_noisy_windows: bool = True  # bỏ cửa sổ nhãn nhiễu ở biên (train và val)
    augment: TCNAugmentConfig = Field(default_factory=TCNAugmentConfig)

    @model_validator(mode="after")
    def _check(self) -> TCNConfig:
        if len(self.dilations) != self.n_blocks:
            raise ValueError("len(dilations) phải bằng n_blocks")
        if self.channels % self.norm_groups != 0:
            raise ValueError("channels phải chia hết cho norm_groups (GroupNorm)")
        if self.num_classes != NUM_ACTIONS:
            raise ValueError(f"num_classes phải bằng {NUM_ACTIONS} (số nhãn hành động)")
        return self


class LightGBMParams(_Cfg):
    """Siêu tham số LightGBM cho mô hình khó nuốt (dữ liệu phiên rất nhỏ)."""

    n_estimators: int = Field(200, ge=1)
    learning_rate: float = Field(0.05, gt=0.0)
    num_leaves: int = Field(15, ge=2)
    min_child_samples: int = Field(5, ge=1)
    subsample: float = Field(0.8, gt=0.0, le=1.0)
    colsample_bytree: float = Field(0.8, gt=0.0, le=1.0)
    reg_lambda: float = Field(1.0, ge=0.0)


class LogisticParams(_Cfg):
    """Siêu tham số hồi quy logistic."""

    C: float = Field(1.0, gt=0.0)
    max_iter: int = Field(1000, ge=1)


class DifficultyConfig(_Cfg):
    """Mô hình khó nuốt và các ngưỡng luật (baseline). Giá trị ngưỡng là khởi tạo."""

    model: Literal["gbm", "logistic", "rule"] = "gbm"
    multiple_sips_min: int = Field(3, ge=2)
    long_duration_sec: float = Field(30.0, gt=0.0)
    cough_min: int = Field(1, ge=1)
    retry_min: int = Field(1, ge=1)  # số lần đưa thuốc lên miệng THÊM ngoài lần đầu
    compute_importance: bool = True
    target: Literal["outcome", "any_flag"] = "outcome"  # nhãn dương (xem models/difficulty.py)
    threshold: float = Field(0.5, ge=0.0, le=1.0)  # ngưỡng xác suất -> khó nuốt; khởi tạo
    min_run_sec: float = Field(0.25, ge=0.0)  # đoạn hành động ngắn hơn bị bỏ khi đếm
    head_tilt_deg: float = Field(12.0, gt=0.0)  # lệch head_pitch so với trung vị phiên
    chewing_chin_energy_min: float = Field(0.2, ge=0.0)  # IOD/s; khởi tạo, chưa tinh chỉnh
    permutation_repeats: int = Field(20, ge=1)
    lightgbm: LightGBMParams = Field(default_factory=LightGBMParams)
    logistic: LogisticParams = Field(default_factory=LogisticParams)


# --------------------------------------------------------------------------- VLM, sự kiện


class VLMKeyframesConfig(_Cfg):
    """Số khung then chốt gửi VLM."""

    min_frames: int = Field(4, ge=1)
    max_frames: int = Field(8, ge=1)
    image_max_side: int = Field(768, ge=64)
    jpeg_quality: int = Field(85, ge=1, le=100)

    @model_validator(mode="after")
    def _check(self) -> VLMKeyframesConfig:
        if self.min_frames > self.max_frames:
            raise ValueError("min_frames không được lớn hơn max_frames")
        return self


class VLMConfig(_Cfg):
    """VLM tắt mặc định. Khóa API chỉ đọc từ biến môi trường ``api_key_env``."""

    enabled: bool = False
    backend: Literal["anthropic", "mock"] = "mock"
    model: str = "claude-sonnet-5-5"  # cần đối chiếu tài liệu chính thức ở GĐ 5
    api_key_env: str = "ANTHROPIC_API_KEY"
    max_retries: int = Field(2, ge=0, le=5)
    timeout_sec: float = Field(30.0, gt=0.0)
    max_tokens: int = Field(400, ge=1)
    temperature: float = Field(0.0, ge=0.0, le=1.0)
    blur_faces: bool = True
    mock_seed: int = 0
    # None = chưa điền giá liệt kê; chi phí ước tính sẽ là None thay vì số bịa.
    price_per_mtok_input: float | None = Field(None, ge=0.0)
    price_per_mtok_output: float | None = Field(None, ge=0.0)
    keyframes: VLMKeyframesConfig = Field(default_factory=VLMKeyframesConfig)


class EventsConfig(_Cfg):
    """Xuất sự kiện JSON."""

    output_dir: str = "results/events"


class AlertsConfig(_Cfg):
    """Cảnh báo; token Telegram đọc từ biến môi trường."""

    console_enabled: bool = True
    telegram_enabled: bool = False
    telegram_token_env: str = "TELEGRAM_BOT_TOKEN"
    telegram_chat_id_env: str = "TELEGRAM_CHAT_ID"
    min_interval_sec: float = Field(300.0, ge=0.0)
    max_per_hour: int = Field(6, ge=1)
    alert_outcomes: list[Outcome] = Field(
        default_factory=lambda: [
            Outcome.MISSED,
            Outcome.SUSPECTED_NOT_SWALLOWED,
            Outcome.DIFFICULTY_SWALLOWING,
            Outcome.NEEDS_REVIEW,
        ]
    )


class DoseWindow(_Cfg):
    """Cửa sổ uống thuốc: time ± tolerance_min."""

    name: str
    time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    tolerance_min: int = Field(30, ge=0)


class ScheduleConfig(_Cfg):
    """Lịch uống thuốc."""

    timezone: str = "Asia/Ho_Chi_Minh"
    windows: list[DoseWindow] = Field(
        default_factory=lambda: [DoseWindow(name="sang", time="08:00", tolerance_min=30)]
    )


class RuntimeConfig(_Cfg):
    """Chạy thời gian thực."""

    camera_index: int = Field(0, ge=0)
    queue_maxsize: int = Field(8, ge=1)
    vlm_async: bool = True
    log_latency_every_n: int = Field(100, ge=1)
    latency_warmup_frames: int = Field(3, ge=0)  # bỏ các khung đầu khi thống kê độ trễ
    max_session_sec: float = Field(300.0, gt=0.0)  # phiên dài hơn bị kết thúc (chống vòng lặp)


# --------------------------------------------------------------------------- dữ liệu


class SplitConfig(_Cfg):
    """Chia tập THEO subject."""

    train: float = Field(0.6, ge=0.0, le=1.0)
    val: float = Field(0.2, ge=0.0, le=1.0)
    test: float = Field(0.2, ge=0.0, le=1.0)
    hard_test_subjects: int = Field(1, ge=0)
    kfold: int = Field(5, ge=2)

    @model_validator(mode="after")
    def _check(self) -> SplitConfig:
        if abs(self.train + self.val + self.test - 1.0) > 1e-6:
            raise ValueError("train + val + test phải bằng 1")
        return self


class HardConditions(_Cfg):
    """Điều kiện được coi là khó; subject có nhiều phiên khó nhất vào test khó."""

    lighting: list[str] = Field(default_factory=lambda: ["low", "backlit"])
    camera_angle: list[str] = Field(default_factory=lambda: ["side", "high"])


class DataValidationConfig(_Cfg):
    """Ngưỡng kiểm tra bộ dữ liệu."""

    min_class_share: float = Field(0.005, ge=0.0, lt=1.0)
    gap_tolerance_sec: float = Field(0.05, ge=0.0)
    overlap_tolerance_sec: float = Field(1e-3, ge=0.0)
    max_session_time_sec: float = Field(600.0, gt=0.0)


class DataConfig(_Cfg):
    """Bố cục và từ vựng của bộ dữ liệu."""

    clip_dir: str = "clips"
    clip_extensions: list[str] = Field(
        default_factory=lambda: [".npz", ".mp4", ".avi", ".mov", ".mkv"]
    )
    annotations_file: str = "annotations.csv"
    sessions_file: str = "sessions.json"
    splits_file: str = "splits.json"
    lighting_values: list[str] = Field(default_factory=lambda: ["normal", "low", "backlit"])
    camera_angle_values: list[str] = Field(default_factory=lambda: ["frontal", "side", "high"])
    pill_types: list[str] = Field(
        default_factory=lambda: ["round_tablet", "oval_tablet", "capsule", "small_tablet"]
    )
    hard_conditions: HardConditions = Field(default_factory=HardConditions)
    split: SplitConfig = Field(default_factory=SplitConfig)
    validation: DataValidationConfig = Field(default_factory=DataValidationConfig)

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if not set(self.hard_conditions.lighting) <= set(self.lighting_values):
            raise ValueError("hard_conditions.lighting phải thuộc lighting_values")
        if not set(self.hard_conditions.camera_angle) <= set(self.camera_angle_values):
            raise ValueError("hard_conditions.camera_angle phải thuộc camera_angle_values")
        return self


class RandomDropoutConfig(_Cfg):
    """Mất quan sát ngẫu nhiên ngắn trong dữ liệu tổng hợp."""

    rate_per_min: dict[str, float] = Field(
        default_factory=lambda: {"yolo": 0.3, "face": 1.0, "hand": 1.5, "pose": 1.0}
    )
    length_sec: tuple[float, float] = (0.1, 0.8)


class S8Config(_Cfg):
    """Kịch bản S8: che khuất dài và nhiễu cao hơn."""

    n_long_dropouts: int = Field(3, ge=0)
    long_dropout_sec: tuple[float, float] = (1.5, 4.0)
    noise_mult: float = Field(2.0, ge=1.0)


class SyntheticConfig(_Cfg):
    """Tham số bộ sinh dữ liệu tổng hợp (không phải tham số của hệ thống suy luận)."""

    n_subjects: int = Field(10, ge=1)
    repeats_per_scenario: int = Field(1, ge=1)
    scenarios: list[str] = Field(default_factory=lambda: [f"S{i}" for i in range(1, 9)])
    tempo_range: tuple[float, float] = (0.9, 1.15)
    lead_idle_sec: tuple[float, float] = (3.0, 6.0)
    tail_idle_sec: tuple[float, float] = (2.0, 5.0)
    noise_std: float = Field(0.05, ge=0.0)
    ar_coef: float = Field(0.9, ge=0.0, lt=1.0)
    smooth_sec: float = Field(0.3, gt=0.0)
    yolo_miss_prob: float = Field(0.03, ge=0.0, le=1.0)
    hand_idle_visible_prob: float = Field(0.5, ge=0.0, le=1.0)
    subject_bias_std_mar: float = Field(0.02, ge=0.0)
    subject_bias_std_pitch_deg: float = Field(3.0, ge=0.0)
    session_condition_keep_prob: float = Field(0.8, ge=0.0, le=1.0)
    lighting_weights: dict[str, float] = Field(
        default_factory=lambda: {"normal": 0.6, "low": 0.2, "backlit": 0.2}
    )
    camera_angle_weights: dict[str, float] = Field(
        default_factory=lambda: {"frontal": 0.6, "side": 0.2, "high": 0.2}
    )
    eye_dist_rel: dict[str, float] = Field(
        default_factory=lambda: {"frontal": 0.12, "side": 0.10, "high": 0.09}
    )
    random_dropout: RandomDropoutConfig = Field(default_factory=RandomDropoutConfig)
    s8: S8Config = Field(default_factory=S8Config)


class MockGeometry(_Cfg):
    """Hình học khuôn mặt của bộ giả lập (đơn vị tương đối)."""

    face_center: tuple[float, float] = (0.5, 0.4)  # chuẩn hóa theo (rộng, cao)
    iod_rel_height: float = Field(0.12, gt=0.0)
    mouth_width_iod: float = Field(0.75, gt=0.0)
    mouth_dy_iod: float = Field(0.9, gt=0.0)
    chin_dy_iod: float = Field(0.8, gt=0.0)


class MockConfig(_Cfg):
    """Detector/MediaPipe giả lập: kịch bản uống thuốc lặp theo chu kỳ + mất quan sát ngẫu nhiên.

    Dữ liệu giả lập KHÔNG phụ thuộc nội dung ảnh; chỉ để kiểm thử đường ống.
    """

    seed: int = 0
    scene_period_sec: float = Field(14.0, gt=0.0)
    dropout_horizon_sec: float = Field(3600.0, gt=0.0)
    dropout_rate_per_min: dict[str, float] = Field(
        default_factory=lambda: {"yolo": 0.3, "face": 1.0, "hand": 1.5, "pose": 1.0}
    )
    dropout_length_sec: tuple[float, float] = (0.1, 0.8)
    geometry: MockGeometry = Field(default_factory=MockGeometry)


class DetectionEvalConfig(_Cfg):
    """Đánh giá phát hiện vật thể (theo cách của Ultralytics: IoU 0,50:0,95 bước 0,05)."""

    conf_floor: float = Field(0.001, ge=0.0, le=1.0)  # conf thấp khi suy luận để vẽ đường cong PR
    nms_iou: float = Field(0.7, ge=0.0, le=1.0)
    iou_start: float = Field(0.5, gt=0.0, le=1.0)
    iou_stop: float = Field(0.95, gt=0.0, le=1.0)
    iou_count: int = Field(10, ge=1)
    pr_conf: float = Field(0.25, ge=0.0, le=1.0)  # điểm vận hành triển khai (conf suy luận)
    # Diện tích hộp thật (pixel^2, ảnh gốc): small < a, medium < b, large >= b (ngưỡng COCO)
    size_area_px: tuple[float, float] = (1024.0, 9216.0)

    @model_validator(mode="after")
    def _check(self) -> DetectionEvalConfig:
        if self.iou_stop < self.iou_start:
            raise ValueError("iou_stop phải >= iou_start")
        lo, hi = self.size_area_px
        if not 0 < lo < hi:
            raise ValueError("size_area_px phải thỏa 0 < small < medium")
        return self


class EvalConfig(_Cfg):
    """Đánh giá."""

    bootstrap_resamples: int = Field(1000, ge=1)
    ci_alpha: float = Field(0.05, gt=0.0, lt=1.0)
    segment_iou: float = Field(0.5, gt=0.0, le=1.0)
    detection: DetectionEvalConfig = Field(default_factory=DetectionEvalConfig)


class YoloDataConfig(_Cfg):
    """Chuyển CVAT -> YOLO và kiểm tra nhãn. Lớp và thứ tự lớp lấy từ ``yolo.classes``."""

    # Tên tệp ảnh phải bắt đầu bằng mã người (nhóm 'subject') để chia tập THEO NGƯỜI.
    subject_regex: str = r"^(?P<subject>[A-Za-z]+_\d+)"
    clip_regex: str = r"^(?P<clip>.+)_f\d+"  # nhóm 'clip': các khung cùng một video
    image_extensions: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )
    min_box_px: float = Field(2.0, gt=0.0)  # hộp có cạnh nhỏ hơn (sau khi cắt) là lỗi
    coord_tolerance_px: float = Field(1.0, ge=0.0)  # tràn khỏi ảnh quá mức này thì cảnh báo
    duplicate_iou: float = Field(0.95, gt=0.0, le=1.0)  # cùng lớp, IoU >= ngưỡng: coi là hộp trùng
    polygons_as_boxes: bool = False  # đa giác/elip -> hộp bao
    copy_images: bool = True  # False: tạo liên kết cứng/mềm thay vì sao chép
    label_aliases: dict[str, str] = Field(default_factory=dict)  # nhãn CVAT -> lớp dự án

    @field_validator("subject_regex", "clip_regex")
    @classmethod
    def _regex(cls, v: str, info: object) -> str:
        pat = re.compile(v)
        group = "subject" if getattr(info, "field_name", "") == "subject_regex" else "clip"
        if group not in pat.groupindex:
            raise ValueError(f"regex phải có nhóm có tên (?P<{group}>...)")
        return v


class YoloAugmentConfig(_Cfg):
    """Tăng cường dữ liệu truyền cho Ultralytics (tên khóa trùng với Ultralytics)."""

    mosaic: float = Field(1.0, ge=0.0, le=1.0)
    mixup: float = Field(0.0, ge=0.0, le=1.0)
    copy_paste: float = Field(0.0, ge=0.0, le=1.0)  # VÔ HIỆU với nhãn chỉ có hộp (xem README)
    close_mosaic: int = Field(10, ge=0)
    hsv_h: float = Field(0.015, ge=0.0, le=1.0)
    hsv_s: float = Field(0.7, ge=0.0, le=1.0)
    hsv_v: float = Field(0.4, ge=0.0, le=1.0)
    degrees: float = Field(0.0, ge=0.0, le=180.0)
    translate: float = Field(0.1, ge=0.0, le=1.0)
    scale: float = Field(0.5, ge=0.0, le=1.0)
    shear: float = Field(0.0, ge=0.0, le=180.0)
    perspective: float = Field(0.0, ge=0.0, le=0.001)
    flipud: float = Field(0.0, ge=0.0, le=1.0)
    fliplr: float = Field(0.5, ge=0.0, le=1.0)


class YoloTrainConfig(_Cfg):
    """Huấn luyện YOLO26. Trọng số khởi tạo = ``yolo26{model_size}.pt``."""

    model_size: Literal["n", "s", "m"] = "n"
    imgsz: Literal[640, 960, 1280] = 640
    epochs: int = Field(100, ge=1)
    batch: int = Field(16, ge=1)
    device: str | None = None  # None: để Ultralytics tự chọn
    workers: int = Field(4, ge=0)
    patience: int = Field(20, ge=0)
    cache: bool = False
    deterministic: bool = True
    pretrained: bool = True
    eval_split: Literal["val"] = "val"  # test/hard_test chỉ chạy khi --final-test
    small_object_hint_share: float = Field(
        0.5, ge=0.0, le=1.0
    )  # gợi ý tăng imgsz khi nhiều vật nhỏ
    augment: YoloAugmentConfig = Field(default_factory=YoloAugmentConfig)


class ActiveLearningConfig(_Cfg):
    """Tiền gán nhãn và chọn ảnh để gán nhãn lại (ưu tiên ảnh độ tin cậy thấp)."""

    conf: float = Field(0.25, ge=0.0, le=1.0)  # chỉ ghi hộp có conf >= ngưỡng vào nhãn tiền gán
    floor: float = Field(0.05, ge=0.0, le=1.0)  # conf tối thiểu khi chấm điểm bất định
    empty_policy: Literal["first", "last", "skip"] = "last"  # ảnh không có phát hiện nào
    budget: int = Field(100, ge=1)
    max_per_clip: int = Field(3, ge=1)  # tránh chọn các khung gần trùng của cùng một clip

    @model_validator(mode="after")
    def _check(self) -> ActiveLearningConfig:
        if self.floor > self.conf:
            raise ValueError("floor không được lớn hơn conf")
        return self


# --------------------------------------------------------------------------- fsm.yaml


class FSMThresholds(_Cfg):
    """Ngưỡng của FSM (giá trị khởi tạo, phải tinh chỉnh trên validation)."""

    pill_present_conf: float = Field(0.5, ge=0.0, le=1.0)
    pill_absent_conf: float = Field(0.2, ge=0.0, le=1.0)
    action_prob_min: float = Field(0.5, ge=0.0, le=1.0)
    near_mouth_dist: float = Field(0.8, gt=0.0)  # đơn vị IOD
    min_state_frames: int = Field(3, ge=1)

    @model_validator(mode="after")
    def _check(self) -> FSMThresholds:
        if self.pill_absent_conf >= self.pill_present_conf:
            raise ValueError("pill_absent_conf phải nhỏ hơn pill_present_conf (hysteresis)")
        return self


class FSMConfig(_Cfg):
    """Cấu hình máy trạng thái: timeout mỗi trạng thái (trừ IDLE) và ngưỡng."""

    timeouts_sec: dict[FSMState, float]
    thresholds: FSMThresholds = Field(default_factory=FSMThresholds)

    @field_validator("timeouts_sec")
    @classmethod
    def _check_timeouts(cls, v: dict[FSMState, float]) -> dict[FSMState, float]:
        expected = set(FSMState) - {FSMState.IDLE}
        if set(v) != expected:
            missing = sorted(s.value for s in expected - set(v))
            extra = sorted(s.value for s in set(v) - expected)
            raise ValueError(f"timeouts_sec thiếu {missing}, thừa {extra}")
        if any(t <= 0 for t in v.values()):
            raise ValueError("Mọi timeout phải > 0")
        return v


# --------------------------------------------------------------------------- fusion.yaml


class StackingConfig(_Cfg):
    """Stacking p_loc = softmax(Wf · [one-hot(s_fsm), p_act_pooled, p_sess])."""

    l2: float = Field(1.0, ge=0.0)
    max_iter: int = Field(500, ge=1)
    lr: float = Field(0.05, gt=0.0)


class SmoothingConfig(_Cfg):
    """Làm mượt và điều kiện phát sự kiện."""

    method: Literal["median", "hysteresis"] = "median"
    median_window: int = Field(5, ge=1)
    hysteresis_high: float = Field(0.6, ge=0.0, le=1.0)
    hysteresis_low: float = Field(0.4, ge=0.0, le=1.0)
    k_consecutive: int = Field(3, ge=1)

    @model_validator(mode="after")
    def _check(self) -> SmoothingConfig:
        if self.hysteresis_low > self.hysteresis_high:
            raise ValueError("hysteresis_low không được lớn hơn hysteresis_high")
        return self


class VLMTriggerConfig(_Cfg):
    """Điều kiện gọi VLM."""

    on_low_margin: bool = True
    on_conflict: bool = True
    on_pill_vanish_no_water: bool = True


class FusionGridConfig(_Cfg):
    """Lưới tìm tham số trên validation."""

    tau_m: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4])
    lam: list[float] = Field(default_factory=lambda: [0.4, 0.6, 0.8])
    k_consecutive: list[int] = Field(default_factory=lambda: [1, 2, 3, 5])


class FusionObjectiveConfig(_Cfg):
    """Mục tiêu: Recall cao cho các lớp ưu tiên dưới ràng buộc cảnh báo giả/giờ."""

    recall_targets: list[Outcome] = Field(
        default_factory=lambda: [Outcome.MISSED, Outcome.DIFFICULTY_SWALLOWING]
    )
    max_false_alerts_per_hour: float = Field(1.0, ge=0.0)  # giá trị khởi tạo


class FusionConfig(_Cfg):
    """Decision gate."""

    tau_m: float = Field(0.2, ge=0.0, le=1.0)
    lam: float = Field(0.6, ge=0.0, le=1.0)
    vlm_strong_conflict_l1: float = Field(1.5, ge=0.0, le=2.0)
    action_presence_thr: float = Field(0.5, ge=0.0, le=1.0)  # hành động "có mặt" (xung đột)
    stacking: StackingConfig = Field(default_factory=StackingConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    vlm_trigger: VLMTriggerConfig = Field(default_factory=VLMTriggerConfig)
    grid: FusionGridConfig = Field(default_factory=FusionGridConfig)
    objective: FusionObjectiveConfig = Field(default_factory=FusionObjectiveConfig)


# --------------------------------------------------------------------------- gốc


class AppConfig(_Cfg):
    """Cấu hình đầy đủ = default.yaml + fsm.yaml + fusion.yaml."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    yolo: YoloConfig = Field(default_factory=YoloConfig)
    mediapipe: MediaPipeConfig = Field(default_factory=MediaPipeConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    windowing: WindowingConfig = Field(default_factory=WindowingConfig)
    tcn: TCNConfig = Field(default_factory=TCNConfig)
    difficulty: DifficultyConfig = Field(default_factory=DifficultyConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    mock: MockConfig = Field(default_factory=MockConfig)
    yolo_data: YoloDataConfig = Field(default_factory=YoloDataConfig)
    yolo_train: YoloTrainConfig = Field(default_factory=YoloTrainConfig)
    active_learning: ActiveLearningConfig = Field(default_factory=ActiveLearningConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    fsm: FSMConfig
    fusion: FusionConfig = Field(default_factory=FusionConfig)

    @property
    def hold_frames(self) -> int:
        """Số khung tối đa giữ giá trị cũ khi một nhóm mất."""
        return round(self.features.hold_max_sec * self.video.fps)

    @property
    def window_sec(self) -> float:
        """Độ dài cửa sổ (giây)."""
        return self.windowing.size_frames / self.video.fps

    @property
    def stride_sec(self) -> float:
        """Bước cửa sổ (giây)."""
        return self.windowing.stride_frames / self.video.fps


# --------------------------------------------------------------------------- ablation


class AblationModules(_Cfg):
    """Khối nào được bật trong một cấu hình ablation."""

    yolo: bool = True
    mediapipe: bool = False
    tcn: bool = False
    fsm: bool = True
    vlm: Literal["off", "selective", "full_clip"] = "off"
    difficulty: Literal["rule", "gbm"] = "rule"


class AblationConfig(_Cfg):
    """Một cấu hình ablation A-F (configs/ablation/<tên>.yaml)."""

    name: Literal["A", "B", "C", "D", "E", "F"]
    description: str
    modules: AblationModules
    overrides: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- bộ nạp


def default_config_dir() -> Path:
    """Thư mục configs: $MEDTRACK_CONFIG_DIR, rồi <repo>/configs, rồi ./configs."""
    env = os.environ.get("MEDTRACK_CONFIG_DIR")
    if env:
        return Path(env)
    repo_configs = Path(__file__).resolve().parents[2] / "configs"
    if repo_configs.is_dir():
        return repo_configs
    return Path.cwd() / "configs"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Không tìm thấy tệp cấu hình: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} phải là một ánh xạ YAML ở mức cao nhất")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Trộn đệ quy ``override`` lên ``base`` và trả về bản sao mới."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(
    config_dir: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> AppConfig:
    """Nạp default.yaml, fsm.yaml, fusion.yaml thành một AppConfig đã kiểm tra.

    Args:
        config_dir: thư mục chứa các tệp YAML; mặc định xem ``default_config_dir``.
        overrides: ánh xạ lồng nhau trộn lên cấu hình đã nạp (dùng cho ablation, test).
    """
    cdir = Path(config_dir) if config_dir else default_config_dir()
    raw = _read_yaml(cdir / "default.yaml")
    for key in ("fsm", "fusion"):
        if key in raw:
            raise ConfigError(
                f"default.yaml không được chứa khóa {key!r}; hãy đặt trong {key}.yaml"
            )
        raw[key] = _read_yaml(cdir / f"{key}.yaml")
    if overrides:
        raw = deep_merge(raw, overrides)
    return AppConfig.model_validate(raw)


def load_ablation(name: str, config_dir: str | Path | None = None) -> AblationConfig:
    """Nạp configs/ablation/<name>.yaml."""
    cdir = Path(config_dir) if config_dir else default_config_dir()
    return AblationConfig.model_validate(_read_yaml(cdir / "ablation" / f"{name}.yaml"))


def apply_ablation(cfg: AppConfig, ablation: AblationConfig) -> AppConfig:
    """Trả về bản sao cấu hình với `overrides`, mô hình khó nuốt và cờ VLM của ablation."""
    raw = cfg.model_dump(mode="json")
    raw = deep_merge(raw, ablation.overrides)
    raw["difficulty"]["model"] = ablation.modules.difficulty
    raw["vlm"]["enabled"] = ablation.modules.vlm != "off"
    return AppConfig.model_validate(raw)

"""Bộ sinh dữ liệu tổng hợp: chuỗi đặc trưng + nhãn cho các kịch bản S1-S8 (có seed).

CHỈ để kiểm thử pipeline đầu-cuối khi chưa có dữ liệu thật. Dữ liệu này dễ phân loại hơn
nhiều so với dữ liệu thật nên KHÔNG được dùng để báo cáo hiệu năng.

Kịch bản (định nghĩa ở đây vì đặc tả đề tài chưa nêu; xem docs/ASSUMPTIONS.md):
    S1 uống thuốc bình thường              -> TAKEN
    S2 không có hoạt động uống thuốc       -> MISSED
    S3 đưa thuốc lên miệng, không uống nước, thuốc biến mất -> SUSPECTED_NOT_SWALLOWED
    S4 uống nhiều ngụm, kéo dài            -> TAKEN (cờ multiple_sips, long_duration)
    S5 ho + thử lại                        -> DIFFICULTY_SWALLOWING
    S6 nhổ thuốc ra                        -> SUSPECTED_NOT_SWALLOWED (cờ spit_out)
    S7 nhai thuốc rồi uống                 -> TAKEN (cờ chewing)
    S8 bị che khuất lâu, nhiễu cao, không kiểm tra miệng -> TAKEN (ca khó)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.annotations import (
    ClipArrays,
    Segment,
    SessionRecord,
    frame_labels_to_segments,
    save_clip_npz,
    write_segments_csv,
    write_sessions_json,
)
from medtrack.features.missing import apply_hold_decay
from medtrack.features.spec import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    GROUP_SLICES,
    GROUPS,
    MOUTH_REF_IDX,
    NUM_FEATURES,
    NUM_MASKS,
    count_mask_violations,
)
from medtrack.schemas import ACTION_INDEX, Action, DifficultyFlag, Outcome

# --------------------------------------------------------------------------- kịch bản


@dataclass(frozen=True)
class Step:
    """Một bước của kịch bản: nhãn hành động, khoảng thời lượng (giây), cờ nhai."""

    label: Action
    dur: tuple[float, float]
    chew: bool = False


@dataclass(frozen=True)
class Scenario:
    """Kịch bản sinh dữ liệu."""

    sid: str
    description: str
    outcome: Outcome
    steps: tuple[Step, ...]
    verified: bool
    heavy_dropout: bool = False


def _st(label: Action, lo: float, hi: float, chew: bool = False) -> Step:
    return Step(label, (lo, hi), chew)


_A = Action
_S4_CYCLE = (_st(_A.DRINK_WATER, 3, 4), _st(_A.SWALLOW, 1.5, 2.5), _st(_A.IDLE, 3.5, 5))

SCENARIOS: dict[str, Scenario] = {
    "S1": Scenario(
        "S1",
        "uống bình thường",
        Outcome.TAKEN,
        (
            _st(_A.PICK_PILL, 1.5, 3),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SWALLOW, 1, 2),
            _st(_A.OPEN_MOUTH_CHECK, 1.5, 3),
        ),
        verified=True,
    ),
    "S2": Scenario(
        "S2", "không uống thuốc", Outcome.MISSED, (_st(_A.IDLE, 20, 30),), verified=False
    ),
    "S3": Scenario(
        "S3",
        "thuốc biến mất, không uống nước",
        Outcome.SUSPECTED_NOT_SWALLOWED,
        (_st(_A.PICK_PILL, 1.5, 3), _st(_A.PILL_TO_MOUTH, 1, 2), _st(_A.IDLE, 4, 8)),
        verified=False,
    ),
    "S4": Scenario(
        "S4",
        "nhiều ngụm, kéo dài",
        Outcome.TAKEN,
        (
            _st(_A.PICK_PILL, 1.5, 3),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            *(_S4_CYCLE * 4),
            _st(_A.OPEN_MOUTH_CHECK, 1.5, 3),
        ),
        verified=True,
    ),
    "S5": Scenario(
        "S5",
        "ho và thử lại",
        Outcome.DIFFICULTY_SWALLOWING,
        (
            _st(_A.PICK_PILL, 1.5, 2.5),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.COUGH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SWALLOW, 1, 2),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SWALLOW, 1, 2),
            _st(_A.OPEN_MOUTH_CHECK, 1.5, 2.5),
        ),
        verified=True,
    ),
    "S6": Scenario(
        "S6",
        "nhổ thuốc ra",
        Outcome.SUSPECTED_NOT_SWALLOWED,
        (
            _st(_A.PICK_PILL, 1.5, 3),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SPIT_OUT, 1, 2),
            _st(_A.IDLE, 2, 4),
        ),
        verified=False,
    ),
    "S7": Scenario(
        "S7",
        "nhai thuốc rồi uống",
        Outcome.TAKEN,
        (
            _st(_A.PICK_PILL, 1.5, 3),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.IDLE, 4, 7, chew=True),  # không có nhãn 'chewing' nên nhai được gán 'idle'
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SWALLOW, 1, 2),
            _st(_A.OPEN_MOUTH_CHECK, 1.5, 3),
        ),
        verified=True,
    ),
    "S8": Scenario(
        "S8",
        "che khuất lâu, không kiểm tra miệng",
        Outcome.TAKEN,
        (
            _st(_A.PICK_PILL, 1.5, 3),
            _st(_A.PILL_TO_MOUTH, 1, 2),
            _st(_A.DRINK_WATER, 2, 3),
            _st(_A.SWALLOW, 1, 2),
            _st(_A.IDLE, 2, 4),
        ),
        verified=False,
        heavy_dropout=True,
    ),
}

# --------------------------------------------------------------------------- tiềm ẩn

_LATENTS = (
    "pill", "pill_near", "cup", "cup_near", "cont", "cont_near",
    "hand_near", "mar", "pitch", "speed", "open", "elbow",
)  # fmt: skip
_NOISE_SCALE = np.array([1, 1, 1, 1, 1, 1, 1, 0.3, 30, 1, 1, 60], dtype=np.float64)
# Giá trị đích của từng tiềm ẩn theo nhãn hành động.
_PROFILE: dict[Action, tuple[float, ...]] = {
    _A.IDLE: (0.0, 0.0, 0.6, 0.0, 0.8, 0.0, 0.0, 0.05, 0.0, 0.1, 0.7, 165.0),
    _A.PICK_PILL: (0.85, 0.0, 0.6, 0.0, 0.8, 0.2, 0.3, 0.05, 0.0, 1.2, 0.1, 140.0),
    _A.PILL_TO_MOUTH: (0.8, 1.0, 0.6, 0.0, 0.5, 0.0, 1.0, 0.30, 0.0, 1.0, 0.1, 70.0),
    _A.DRINK_WATER: (0.0, 0.0, 0.85, 1.0, 0.5, 0.0, 0.9, 0.20, -20.0, 0.4, 0.8, 60.0),
    _A.SWALLOW: (0.0, 0.0, 0.6, 0.3, 0.5, 0.0, 0.2, 0.08, -8.0, 0.1, 0.7, 120.0),
    _A.COUGH: (0.0, 0.0, 0.6, 0.1, 0.5, 0.0, 0.5, 0.45, 15.0, 0.8, 0.8, 90.0),
    _A.SPIT_OUT: (0.6, 0.7, 0.6, 0.0, 0.5, 0.0, 0.8, 0.40, 25.0, 1.0, 0.5, 80.0),
    _A.OPEN_MOUTH_CHECK: (0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.65, -5.0, 0.1, 0.7, 160.0),
}
_PROFILE_ARRAY = np.array([_PROFILE[a] for a in Action], dtype=np.float64)  # (8, L)
_L = {name: i for i, name in enumerate(_LATENTS)}
_IDLE = ACTION_INDEX["idle"]


@dataclass(frozen=True)
class SubjectProfile:
    """Đặc điểm riêng của một người (cố định qua các phiên)."""

    subject_id: str
    tempo: float
    eye_dist_jitter: float
    mar_bias: float
    pitch_bias: float
    lighting: str
    camera_angle: str


@dataclass(frozen=True)
class SyntheticSession:
    """Một phiên tổng hợp: clip + nhãn phiên + nhãn đoạn."""

    clip: ClipArrays
    record: SessionRecord
    segments: list[Segment]


# --------------------------------------------------------------------------- tiện ích


def _weighted_choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=np.float64)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def make_subject_profile(cfg: AppConfig, seed: int, subj_idx: int) -> SubjectProfile:
    """Tạo đặc điểm cố định cho subject thứ ``subj_idx`` (độc lập với số subject)."""
    sc = cfg.synthetic
    rng = np.random.default_rng(np.random.SeedSequence([seed, subj_idx, 999]))
    return SubjectProfile(
        subject_id=f"subj_{subj_idx:03d}",
        tempo=float(rng.uniform(*sc.tempo_range)),
        eye_dist_jitter=float(rng.uniform(0.9, 1.1)),
        mar_bias=float(rng.normal(0.0, sc.subject_bias_std_mar)),
        pitch_bias=float(rng.normal(0.0, sc.subject_bias_std_pitch_deg)),
        lighting=_weighted_choice(rng, sc.lighting_weights),
        camera_angle=_weighted_choice(rng, sc.camera_angle_weights),
    )


def _count_runs(mask: np.ndarray) -> int:
    """Số đoạn liên tiếp True trong mảng bool."""
    m = mask.astype(np.int8)
    return int(np.count_nonzero(np.diff(m) == 1) + (1 if m.size and m[0] else 0))


def _build_frame_labels(
    scn: Scenario, tempo: float, rng: np.random.Generator, cfg: AppConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Dựng nhãn theo khung và cờ nhai theo khung từ kịch bản."""
    fps = cfg.video.fps
    sc = cfg.synthetic
    parts: list[tuple[int, int, bool]] = [
        (_IDLE, max(2, round(rng.uniform(*sc.lead_idle_sec) * fps)), False)
    ]
    for step in scn.steps:
        n = max(2, round(rng.uniform(*step.dur) * tempo * fps))
        parts.append((ACTION_INDEX[step.label.value], n, step.chew))
    parts.append((_IDLE, max(2, round(rng.uniform(*sc.tail_idle_sec) * fps)), False))
    labels = np.concatenate([np.full(n, lab, dtype=np.int8) for lab, n, _ in parts])
    chew = np.concatenate([np.full(n, c, dtype=bool) for _, n, c in parts])
    return labels, chew


def _smooth(arr: np.ndarray, width: int) -> np.ndarray:
    """Làm trơn hộp theo trục thời gian (đệm biên bằng giá trị biên)."""
    if width <= 1:
        return arr
    left = width // 2
    padded = np.pad(arr, ((left, width - 1 - left), (0, 0)), mode="edge")
    kernel = np.ones(width) / width
    return np.stack(
        [np.convolve(padded[:, j], kernel, mode="valid") for j in range(arr.shape[1])], axis=1
    )


def _ar1(rng: np.random.Generator, n: int, dim: int, a: float) -> np.ndarray:
    """Nhiễu AR(1) có phương sai đơn vị."""
    eps = rng.standard_normal((n, dim))
    out = np.empty_like(eps)
    out[0] = eps[0]
    scale = np.sqrt(1.0 - a * a)
    for t in range(1, n):
        out[t] = a * out[t - 1] + scale * eps[t]
    return out


def _latents_to_features(
    labels: np.ndarray,
    chew: np.ndarray,
    rng: np.random.Generator,
    cfg: AppConfig,
    prof: SubjectProfile,
    camera_angle: str,
    noise_mult: float,
) -> np.ndarray:
    """Sinh ma trận đặc trưng "đầy đủ" (chưa che khuất) (T, NUM_FEATURES)."""
    sc = cfg.synthetic
    fps = cfg.video.fps
    n = len(labels)
    width = max(1, round(sc.smooth_sec * fps))
    lat = _smooth(_PROFILE_ARRAY[labels], width)
    lat = lat + _ar1(rng, n, len(_LATENTS), sc.ar_coef) * (sc.noise_std * noise_mult * _NOISE_SCALE)

    def col(name: str) -> np.ndarray:
        return lat[:, _L[name]]

    near = {k: np.clip(col(k), 0.0, 1.0) for k in ("pill_near", "cup_near", "cont_near")}
    hand_near = np.clip(col("hand_near"), 0.0, 1.0)
    open_ = np.clip(col("open"), 0.0, 1.0)
    t = np.arange(n) / fps
    out = np.zeros((n, NUM_FEATURES), dtype=np.float64)
    ix = FEATURE_INDEX

    # --- yolo: conf, rồi dx/dy/dist chỉ có nghĩa khi conf > 0
    miss = rng.random((n, 3)) < sc.yolo_miss_prob
    specs = (
        ("pill", "pill", "pill_near", 1.2, 1.0, 0.1),
        ("cup", "cup", "cup_near", 1.8, 2.0, 0.05),
        ("container", "cont", "cont_near", 2.0, 2.2, 0.1),
    )
    for j, (obj, lat_conf, lat_near, ax, ay, ay0) in enumerate(specs):
        conf = np.clip(col(lat_conf), 0.0, 1.0)
        conf = np.where(conf < cfg.yolo.conf, 0.0, conf)  # YOLO không phát dưới ngưỡng conf
        conf = np.where(miss[:, j], 0.0, conf)
        dx = (1.0 - near[lat_near]) * ax
        dy = (1.0 - near[lat_near]) * ay + ay0
        present = conf > 0.0
        out[:, ix[f"{obj}_conf"]] = conf
        out[:, ix[f"{obj}_dx"]] = np.where(present, dx, 0.0)
        out[:, ix[f"{obj}_dy"]] = np.where(present, dy, 0.0)
        out[:, ix[f"{obj}_dist"]] = np.where(present, np.hypot(dx, dy), 0.0)

    # --- face
    sw = labels == ACTION_INDEX["swallow"]
    cough = labels == ACTION_INDEX["cough"]
    drink = labels == ACTION_INDEX["drink_water"]
    phase = rng.uniform(0, 2 * np.pi, size=3)
    chin = (
        sw * 0.8 * np.sin(2 * np.pi * 2.0 * t + phase[0])
        + chew * 0.5 * np.sin(2 * np.pi * 1.5 * t + phase[1])
        + cough * 1.0 * np.sin(2 * np.pi * 3.0 * t + phase[2])
        + drink * 0.1 * rng.standard_normal(n)
    )
    face_noise = _ar1(rng, n, 2, sc.ar_coef)
    out[:, ix["mar"]] = np.clip(col("mar") + prof.mar_bias, 0.0, 1.0)
    out[:, ix["head_pitch"]] = col("pitch") + prof.pitch_bias
    out[:, ix["head_yaw"]] = 3.0 * noise_mult * face_noise[:, 0]
    out[:, ix["chin_vy"]] = chin + 0.05 * noise_mult * face_noise[:, 1]
    out[:, ix["chin_vy"]][0] = 0.0
    eye = cfg.synthetic.eye_dist_rel[camera_angle] * prof.eye_dist_jitter
    out[:, ix["eye_dist_rel"]] = eye + 0.002 * rng.standard_normal(n)

    # --- hand
    far = 1.0 - hand_near
    index_d = 0.1 + far * 1.9
    out[:, ix["hand_index_mouth_dist"]] = index_d
    out[:, ix["hand_thumb_mouth_dist"]] = index_d + 0.05
    out[:, ix["hand_wrist_mouth_dist"]] = index_d + 0.5 * far + 0.2
    out[:, ix["hand_wrist_speed"]] = np.clip(col("speed"), 0.0, None)
    out[:, ix["hand_pinch_dist"]] = 0.15 + open_ * 0.9
    out[:, ix["hand_openness"]] = 0.8 + open_

    # --- pose
    pose_noise = _ar1(rng, n, 1, sc.ar_coef)[:, 0]
    out[:, ix["pose_head_tilt"]] = 0.2 * col("pitch") + 4.0 * noise_mult * pose_noise
    out[:, ix["pose_elbow_angle"]] = np.clip(col("elbow"), 0.0, 180.0)
    out[:, ix["pose_wrist_dx"]] = far * 1.3
    out[:, ix["pose_wrist_dy"]] = far * 1.5 + 0.1
    if not np.isfinite(out).all():
        raise FloatingPointError("Đặc trưng tổng hợp chứa NaN/Inf")
    return out


def _random_events(
    rng: np.random.Generator,
    n: int,
    fps: float,
    rate_per_min: float,
    length_sec: tuple[float, float],
) -> list[tuple[int, int]]:
    """Các khoảng [bắt đầu, kết thúc) mất quan sát ngẫu nhiên."""
    k = int(rng.poisson(rate_per_min * n / fps / 60.0))
    events = []
    for _ in range(k):
        start = int(rng.integers(0, n))
        length = max(1, round(rng.uniform(*length_sec) * fps))
        events.append((start, min(n, start + length)))
    return events


def _visibility(
    labels: np.ndarray, scn: Scenario, rng: np.random.Generator, cfg: AppConfig
) -> dict[str, np.ndarray]:
    """Mảng bool quan sát được theo từng nhóm."""
    sc = cfg.synthetic
    fps = cfg.video.fps
    n = len(labels)
    vis = {g: np.ones(n, dtype=bool) for g in GROUPS}
    # Tay thường không xuất hiện khi 'idle': mỗi đoạn idle được thấy tay hay không theo xác suất.
    hand = labels != _IDLE
    idle = labels == _IDLE
    start = None
    for i in range(n + 1):
        if i < n and idle[i]:
            if start is None:
                start = i
        elif start is not None:
            hand[start:i] = rng.random() < sc.hand_idle_visible_prob
            start = None
    vis["hand"] = hand
    for g in GROUPS:
        for a, b in _random_events(
            rng, n, fps, sc.random_dropout.rate_per_min[g], sc.random_dropout.length_sec
        ):
            vis[g][a:b] = False
    if scn.heavy_dropout:
        for _ in range(sc.s8.n_long_dropouts):
            g = str(rng.choice(["face", "hand", "pose"]))
            a = int(rng.integers(0, n))
            b = min(n, a + max(1, round(rng.uniform(*sc.s8.long_dropout_sec) * fps)))
            vis[g][a:b] = False
    return vis


def _apply_masks(
    feats: np.ndarray, vis: dict[str, np.ndarray], hold_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Áp quy tắc giữ-suy-giảm theo nhóm và đặt đặc trưng cần tham chiếu miệng về 0 khi mất mặt."""
    out = np.zeros_like(feats)
    masks = np.zeros((len(feats), NUM_MASKS), dtype=np.uint8)
    for gi, g in enumerate(GROUPS):
        sl = GROUP_SLICES[g]
        out[:, sl], masks[:, gi] = apply_hold_decay(feats[:, sl], vis[g], hold_frames)
    face_off = masks[:, GROUPS.index("face")] == 0
    out[np.ix_(face_off, MOUTH_REF_IDX)] = 0.0
    return out, masks


# --------------------------------------------------------------------------- sinh phiên


def generate_session(
    cfg: AppConfig,
    prof: SubjectProfile,
    scenario_id: str,
    rep: int,
    seed: int,
    subj_idx: int,
) -> SyntheticSession:
    """Sinh một phiên tổng hợp (kết quả tái lập được theo seed, subj_idx, kịch bản, rep)."""
    scn = SCENARIOS[scenario_id]
    sc = cfg.synthetic
    fps = cfg.video.fps
    scn_idx = int(scenario_id[1:])
    rng = np.random.default_rng(np.random.SeedSequence([seed, subj_idx, scn_idx, rep]))

    lighting = prof.lighting
    camera = prof.camera_angle
    if rng.random() > sc.session_condition_keep_prob:
        lighting = str(rng.choice(cfg.data.lighting_values))
        camera = str(rng.choice(cfg.data.camera_angle_values))
    pill_type = str(rng.choice(cfg.data.pill_types))

    labels, chew = _build_frame_labels(scn, prof.tempo, rng, cfg)
    noise_mult = sc.s8.noise_mult if scn.heavy_dropout else 1.0
    feats = _latents_to_features(labels, chew, rng, cfg, prof, camera, noise_mult)
    vis = _visibility(labels, scn, rng, cfg)
    feats_m, masks = _apply_masks(feats, vis, cfg.hold_frames)
    if count_mask_violations(feats_m, masks) != 0:
        raise AssertionError("Vi phạm bất biến mask (lỗi trong bộ sinh)")

    clip_id = f"{prof.subject_id}_{scenario_id}_{rep:02d}"
    clip = ClipArrays(features=feats_m.astype(np.float32), masks=masks, labels=labels, fps=fps)
    nonidle = np.flatnonzero(labels != _IDLE)
    time_to_complete = float((nonidle[-1] + 1 - nonidle[0]) / fps) if nonidle.size else None
    num_sips = _count_runs(labels == ACTION_INDEX["drink_water"])

    flags: list[DifficultyFlag] = []
    if num_sips >= cfg.difficulty.multiple_sips_min:
        flags.append(DifficultyFlag.MULTIPLE_SIPS)
    if time_to_complete is not None and time_to_complete > cfg.difficulty.long_duration_sec:
        flags.append(DifficultyFlag.LONG_DURATION)
    if _count_runs(labels == ACTION_INDEX["cough"]) >= cfg.difficulty.cough_min:
        flags.append(DifficultyFlag.COUGH)
    if bool(chew.any()):
        flags.append(DifficultyFlag.CHEWING)
    if _count_runs(labels == ACTION_INDEX["spit_out"]) >= 1:
        flags.append(DifficultyFlag.SPIT_OUT)
    if _count_runs(labels == ACTION_INDEX["pill_to_mouth"]) >= 1 + cfg.difficulty.retry_min:
        flags.append(DifficultyFlag.RETRY)
    # GRIMACE không được sinh: 27 đặc trưng khung không có tín hiệu cho nó.

    record = SessionRecord(
        session_id=clip_id,
        subject_id=prof.subject_id,
        outcome=scn.outcome,
        difficulty_flags=flags,
        num_sips=num_sips,
        time_to_complete_sec=time_to_complete,
        verified_by_mouth_check=scn.verified,
        pill_type=pill_type,
        lighting=lighting,
        camera_angle=camera,
        scenario=scenario_id,
    )
    segments = frame_labels_to_segments(labels, fps, clip_id, prof.subject_id)
    return SyntheticSession(clip=clip, record=record, segments=segments)


def generate_dataset(
    cfg: AppConfig,
    out_dir: str | Path,
    n_subjects: int | None = None,
    seed: int | None = None,
) -> list[SessionRecord]:
    """Sinh cả bộ dữ liệu: clips/*.npz, annotations.csv, sessions.json, synthetic_meta.json.

    Returns:
        Danh sách nhãn phiên đã ghi.
    """
    seed = cfg.project.seed if seed is None else seed
    n_subjects = cfg.synthetic.n_subjects if n_subjects is None else n_subjects
    root = Path(out_dir)
    (root / cfg.data.clip_dir).mkdir(parents=True, exist_ok=True)

    all_segments: list[Segment] = []
    records: list[SessionRecord] = []
    for si in range(n_subjects):
        prof = make_subject_profile(cfg, seed, si)
        for sid in cfg.synthetic.scenarios:
            for rep in range(cfg.synthetic.repeats_per_scenario):
                sess = generate_session(cfg, prof, sid, rep, seed, si)
                save_clip_npz(
                    root / cfg.data.clip_dir / f"{sess.record.session_id}.npz",
                    sess.clip,
                    FEATURE_NAMES,
                )
                all_segments += sess.segments
                records.append(sess.record)

    write_segments_csv(root / cfg.data.annotations_file, all_segments)
    write_sessions_json(root / cfg.data.sessions_file, records)
    meta = {
        "synthetic": True,
        "warning": "Dữ liệu tổng hợp chỉ để kiểm thử pipeline; không dùng để báo cáo hiệu năng.",
        "seed": seed,
        "n_subjects": n_subjects,
        "scenarios": {k: v.description for k, v in SCENARIOS.items()},
        "fps": cfg.video.fps,
        "feature_names": list(FEATURE_NAMES),
    }
    (root / "synthetic_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return records

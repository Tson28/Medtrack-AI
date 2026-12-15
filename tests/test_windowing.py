import numpy as np
import pytest

from medtrack.data.annotations import load_clip_npz
from medtrack.features.frame_features import FrameFeatureExtractor
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_INPUT_DIMS, NUM_MASKS
from medtrack.features.windowing import (
    DERIVED_NAMES,
    StreamingWindower,
    derived_for_window,
    majority_label,
    make_windows,
    window_starts,
)
from medtrack.perception.mp_extractor import MockMediaPipe
from medtrack.perception.scene import DemoScene
from medtrack.perception.yolo_detector import MockYoloDetector

IX = FEATURE_INDEX


def _clip(n, seed=0, face_on=True):
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n, NUM_FEATURES)).astype(np.float32)
    masks = np.ones((n, NUM_MASKS), np.uint8)
    if not face_on:
        masks[:, 1] = 0
        feats[:, 12:17] = 0
    return feats, masks


def test_window_geometry_matches_spec(cfg):
    assert cfg.windowing.size_frames == 50 and cfg.windowing.stride_frames == 10
    assert cfg.window_sec == 2.5 and cfg.stride_sec == 0.5


@pytest.mark.parametrize(("n", "expected"), [(49, 0), (50, 1), (59, 1), (60, 2), (200, 16)])
def test_window_count(n, expected):
    assert len(window_starts(n, 50, 10)) == expected


def test_windows_are_exact_slices(cfg):
    feats, masks = _clip(173)
    wb = make_windows(feats, masks, cfg, clip_id="c", subject_id="s")
    assert wb.x.shape == (len(window_starts(173, 50, 10)), 50, NUM_INPUT_DIMS)
    full = np.concatenate([feats, masks.astype(np.float32)], axis=1)
    for i, s in enumerate(wb.start_frames):
        assert np.array_equal(wb.x[i], full[s : s + 50])
    assert wb.clip_ids == ["c"] * len(wb) and wb.subject_ids == ["s"] * len(wb)
    assert wb.y is None and wb.purity is None


def test_window_params_come_from_config(cfg):
    c = cfg.model_copy(deep=True)
    c.windowing.size_frames, c.windowing.stride_frames = 20, 5
    feats, masks = _clip(60)
    wb = make_windows(feats, masks, c)
    assert wb.x.shape[1] == 20 and list(wb.start_frames[:3]) == [0, 5, 10]


def test_clip_shorter_than_window_gives_empty_valid_batch(cfg):
    feats, masks = _clip(30)
    wb = make_windows(feats, masks, cfg, labels=np.zeros(30, np.int8))
    assert len(wb) == 0 and wb.x.shape == (0, 50, NUM_INPUT_DIMS) and wb.derived.shape == (0, 3)


def test_windows_inherit_mask_invariant(cfg):
    """WindowBatch kiểm bất biến mask=0 => đặc trưng 0; cửa sổ từ chuỗi vi phạm phải bị từ chối."""
    feats, masks = _clip(80, face_on=False)
    make_windows(feats, masks, cfg)  # hợp lệ
    feats[5, IX["mar"]] = 0.5  # face_ok = 0 nhưng mar != 0
    with pytest.raises(ValueError):
        make_windows(feats, masks, cfg)


def test_shape_errors(cfg):
    feats, masks = _clip(60)
    with pytest.raises(ValueError):
        make_windows(feats[:, :10], masks, cfg)
    with pytest.raises(ValueError):
        make_windows(feats, masks, cfg, labels=np.zeros(5, np.int8))


# ----------------------------------------------------------------------------- đặc trưng dẫn xuất


def _window(n=50):
    w = np.zeros((n, NUM_INPUT_DIMS), np.float32)
    w[:, NUM_FEATURES : NUM_FEATURES + NUM_MASKS] = 1.0
    return w


def test_derived_names_and_chin_energy():
    assert DERIVED_NAMES == ("chin_energy", "pitch_energy", "pill_frac")
    w = _window()
    w[:, IX["chin_vy"]] = np.tile([1.0, -1.0], 25)  # std = 1
    assert derived_for_window(w, 20.0, 0.5)[0] == pytest.approx(1.0)
    w[:, NUM_FEATURES + 1] = 0.0  # face_ok = 0 -> không có khung hợp lệ
    w[:, 12:17] = 0.0
    assert derived_for_window(w, 20.0, 0.5)[0] == 0.0


def test_chin_energy_ignores_masked_frames():
    w = _window()
    w[:25, IX["chin_vy"]] = np.tile([1.0, -1.0], 13)[:25]
    w[25:, NUM_FEATURES + 1] = 0.0
    w[25:, 12:17] = 0.0
    assert derived_for_window(w, 20.0, 0.5)[0] == pytest.approx(1.0, abs=0.05)


def test_pitch_energy_constant_velocity_is_zero_but_oscillation_is_not():
    w = _window()
    w[:, IX["head_pitch"]] = np.arange(50) * 0.5  # tốc độ không đổi
    assert derived_for_window(w, 20.0, 0.5)[1] == pytest.approx(0.0, abs=1e-6)
    w[:, IX["head_pitch"]] = 10 * np.sin(np.arange(50) * 0.8)
    assert derived_for_window(w, 20.0, 0.5)[1] > 10.0


def test_pitch_energy_only_uses_consecutive_valid_pairs():
    w = _window()
    w[:, IX["head_pitch"]] = 10 * np.sin(np.arange(50) * 0.8)
    w[::2, NUM_FEATURES + 1] = 0.0  # xen kẽ mất mặt -> không có cặp liên tiếp hợp lệ
    w[::2, 12:17] = 0.0
    assert derived_for_window(w, 20.0, 0.5)[1] == 0.0


def test_pill_fraction_uses_config_threshold(cfg):
    w = _window()
    w[:10, IX["pill_conf"]] = 0.9
    w[10:20, IX["pill_conf"]] = 0.5  # đúng bằng ngưỡng: KHÔNG tính (pill_conf > ngưỡng)
    assert derived_for_window(w, 20.0, cfg.windowing.pill_conf_threshold)[2] == pytest.approx(0.2)
    assert derived_for_window(w, 20.0, 0.4)[2] == pytest.approx(0.4)


# ----------------------------------------------------------------------------- nhãn


def test_majority_label_purity_and_ties():
    lab, pur = majority_label(np.array([1] * 30 + [2] * 20))
    assert (lab, pur) == (1, 0.6)
    lab, pur = majority_label(np.array([1] * 25 + [2] * 25))  # hòa -> nhãn khung cuối
    assert (lab, pur) == (2, 0.5)
    lab, pur = majority_label(np.array([1] * 20 + [2] * 20 + [3] * 10))  # hòa không chứa khung cuối
    assert (lab, pur) == (1, 0.4)


def test_label_noise_at_boundaries_is_flagged(cfg):
    n = 200
    feats, masks = _clip(n)
    labels = np.concatenate([np.full(105, 7), np.full(95, 3)]).astype(
        np.int8
    )  # đổi nhãn ở khung 100
    wb = make_windows(feats, masks, cfg, labels=labels)
    for s, y, pur, noisy in zip(wb.start_frames, wb.y, wb.purity, wb.noisy, strict=True):
        n_idle = int(np.sum(labels[s : s + 50] == 7))
        assert pur == max(n_idle, 50 - n_idle) / 50
        assert noisy == (pur < cfg.windowing.min_majority_ratio)
        assert y == (7 if n_idle > 25 else 3)
    pure = wb.purity == 1.0
    assert pure.any() and (~wb.noisy[pure]).all()
    assert wb.noisy.any()  # cửa sổ vắt qua đường biên 50/50 phải bị đánh dấu
    flagged = {int(s) for s, nz in zip(wb.start_frames, wb.noisy, strict=True) if nz}
    assert 80 in flagged and 0 not in flagged and 150 not in flagged  # biên ở 105: 25/25 tại 80


def test_drop_noisy_removes_only_flagged_windows(cfg):
    feats, masks = _clip(200)
    labels = np.concatenate([np.full(105, 7), np.full(95, 3)]).astype(np.int8)
    full = make_windows(feats, masks, cfg, labels=labels)
    kept = make_windows(feats, masks, cfg, labels=labels, drop_noisy=True)
    assert len(kept) == int((~full.noisy).sum()) < len(full)
    assert not kept.noisy.any()
    assert list(kept.start_frames) == [
        s for s, n in zip(full.start_frames, full.noisy, strict=True) if not n
    ]


# ----------------------------------------------------------------------------- streaming


def test_streaming_windower_equals_batch(cfg):
    feats, masks = _clip(213)
    batch = make_windows(feats, masks, cfg)
    sw = StreamingWindower(cfg)
    full = np.concatenate([feats, masks.astype(np.float32)], axis=1)
    out = [w for v in full if (w := sw.push(v)) is not None]
    assert len(out) == len(batch)
    for a, b in zip(out, batch.x, strict=True):
        assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        sw.push(np.zeros(5))
    sw.reset()
    assert sw.push(full[0]) is None


# ----------------------------------------------------------------------------- tích hợp


def test_pipeline_mock_to_windows_end_to_end(cfg):
    scene = DemoScene(cfg.mock)
    mp, yolo = MockMediaPipe(cfg.mock, scene), MockYoloDetector(cfg.mock, scene)
    fe = FrameFeatureExtractor(cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    feats, masks, truth = [], [], []
    for k in range(280):  # đúng 1 chu kỳ 14 s
        t = k / 20.0
        r = fe.update(yolo.detect(frame, t), mp.process(frame, int(round(t * 1000))))
        feats.append(r.values)
        masks.append(r.mask)
        truth.append(scene.state(t).action)
    wb = make_windows(np.stack(feats), np.stack(masks), cfg)
    assert len(wb) == len(window_starts(280, 50, 10)) == 24
    d = dict(zip(wb.derived_names, wb.derived.T, strict=True))
    # cửa sổ chứa pha nuốt phải có năng lượng cằm lớn hơn hẳn cửa sổ đầu (idle)
    sw_idx = [i for i, s in enumerate(wb.start_frames) if truth[s + 25] == "swallow"]
    # cửa sổ cuối chu kỳ (sau khi thuốc biến mất và hết nuốt); idle đầu chu kỳ ngắn hơn một cửa sổ
    idle_idx = [i for i, s in enumerate(wb.start_frames) if s >= 210]
    assert sw_idx and idle_idx
    assert d["chin_energy"][sw_idx].mean() > 3 * d["chin_energy"][idle_idx].mean()
    pill_idx = [i for i, s in enumerate(wb.start_frames) if truth[s + 25] == "pill_to_mouth"]
    assert d["pill_frac"][pill_idx].mean() > 0.5 and d["pill_frac"][idle_idx].mean() < 0.1


def test_windows_from_synthetic_clip_match_annotations(synthetic_root, cfg):
    clip = load_clip_npz(synthetic_root / "clips" / "subj_000_S1_00.npz")
    wb = make_windows(clip.features, clip.masks, cfg, labels=clip.labels, clip_id="c")
    assert len(wb) > 0 and wb.y.min() >= 0
    for s, y, pur in zip(wb.start_frames, wb.y, wb.purity, strict=True):
        assert pur == np.mean(clip.labels[s : s + 50] == y)

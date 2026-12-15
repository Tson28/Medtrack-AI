import math

import numpy as np
import pytest

from helpers import CENTER, IOD, MOUTH, SIZE, det, face_obs, hand_obs, mp_result, pose_obs
from medtrack.features.frame_features import (
    FrameFeatureExtractor,
    angle_at,
    compute_mar,
    hand_openness,
    head_tilt_deg,
    inter_eye_distance,
    mouth_center,
    normalized_distance,
    to_px,
)
from medtrack.features.missing import GroupHold, apply_hold_decay
from medtrack.features.spec import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    GROUP_SLICES,
    GROUPS,
    MOUTH_REF_IDX,
    NUM_FEATURES,
    count_mask_violations,
)
from medtrack.perception.mp_extractor import (
    MockMediaPipe,
    build_face_landmarks,
    build_hand_landmarks,
    euler_yxz_from_matrix,
    rotation_matrix_yxz,
)
from medtrack.perception.scene import DemoScene
from medtrack.perception.yolo_detector import MockYoloDetector
from medtrack.schemas import YoloClass

IX = FEATURE_INDEX
YOLO, FACE, HAND, POSE = range(4)


def feat(res, name):
    return float(res.values[IX[name]])


@pytest.fixture()
def fe(cfg):
    return FrameFeatureExtractor(cfg)


@pytest.fixture()
def dropout_cfg(cfg):
    """Cấu hình mock mất quan sát dày và đủ dài (> 0,5 s) để mỗi nhóm có lúc mask = 0."""
    c = cfg.model_copy(deep=True)
    c.mock.dropout_rate_per_min = {"yolo": 8.0, "face": 12.0, "hand": 12.0, "pose": 12.0}
    c.mock.dropout_length_sec = (0.2, 1.6)
    return c


# ----------------------------------------------------------------------------- MAR


@pytest.mark.parametrize("mar", [0.0, 0.05, 0.4, 0.65, 1.2])
def test_mar_matches_definition_on_non_square_image(fe, mar):
    """MAR = |y13-y14| / |x78-x308| tính trên PIXEL; ảnh 640x480 không được làm méo."""
    face = face_obs(mar=mar)
    px = to_px(face.landmarks, SIZE)
    assert compute_mar(px) == pytest.approx(mar, abs=1e-9)
    res = fe.update([], mp_result(face=face))
    assert feat(res, "mar") == pytest.approx(mar, abs=1e-6)
    # chứng minh tọa độ chuẩn hóa sẽ cho kết quả khác (nếu quên đổi sang pixel)
    norm = face.landmarks[:, :2]
    naive = abs(norm[13, 1] - norm[14, 1]) / abs(norm[78, 0] - norm[308, 0])
    assert naive != pytest.approx(mar, abs=1e-3) or mar == 0.0


def test_mar_degenerate_mouth_width_is_unobserved(fe):
    face = face_obs()
    face.landmarks[78] = face.landmarks[308]  # miệng rộng 0
    assert compute_mar(to_px(face.landmarks, SIZE)) is None
    res = fe.update([], mp_result(face=face))
    assert res.mask[FACE] == 0 and not res.raw_ok[FACE]


def test_mouth_center_and_iod_exact():
    px = to_px(face_obs(mar=0.7).landmarks, SIZE)
    assert mouth_center(px) == pytest.approx(MOUTH, abs=1e-9)
    assert inter_eye_distance(px) == pytest.approx(IOD, abs=1e-9)


def test_tiny_iod_is_treated_as_no_face(fe, cfg):
    res = fe.update([], mp_result(face=face_obs(iod=cfg.features.min_iod_px / 2)))
    assert res.mask[FACE] == 0


# ------------------------------------------------------------ khoảng cách tay-miệng


def test_hand_mouth_distances_normalized_by_iod(fe):
    wrist = (MOUTH[0] + 2.0 * IOD, MOUTH[1])  # cổ tay cách miệng đúng 2 IOD sang phải
    hand = hand_obs(wrist=wrist, palm=60.0, openness=1.5, pinch=30.0)
    res = fe.update([], mp_result(face=face_obs(), hands=[hand]))
    assert feat(res, "hand_wrist_mouth_dist") == pytest.approx(2.0, abs=1e-5)
    px = to_px(hand.landmarks, SIZE)
    mouth = np.array(MOUTH)
    assert feat(res, "hand_index_mouth_dist") == pytest.approx(
        np.linalg.norm(px[8] - mouth) / IOD, abs=1e-5
    )
    assert feat(res, "hand_thumb_mouth_dist") == pytest.approx(
        np.linalg.norm(px[4] - mouth) / IOD, abs=1e-5
    )
    assert feat(res, "hand_pinch_dist") == pytest.approx(30.0 / IOD, abs=1e-5)
    assert feat(res, "hand_openness") == pytest.approx(1.5, abs=1e-5)
    assert res.mask[HAND] == 1


def test_normalized_values_are_scale_invariant(cfg):
    """Nhân đôi mọi độ dài (ảnh và cảnh) không làm đổi đặc trưng chuẩn hóa."""

    def run(k: float):
        size = (int(640 * k), int(480 * k))
        center, iod = (CENTER[0] * k, CENTER[1] * k), IOD * k
        mouth = (center[0], center[1] + 0.9 * iod)
        wrist = (mouth[0] + 1.3 * iod, mouth[1] + 0.4 * iod)
        e = FrameFeatureExtractor(cfg)
        dets = [det(YoloClass.CUP, mouth[0] + 0.5 * iod, mouth[1] + 1.0 * iod, half=0.3 * iod)]
        return e.update(
            dets,
            mp_result(
                size,
                face_obs(size, center, iod),
                [hand_obs(size, wrist, 60 * k, 1.4, 25 * k)],
            ),
        )

    a, b = run(1.0), run(2.0)
    for name in (
        "hand_index_mouth_dist", "hand_thumb_mouth_dist", "hand_wrist_mouth_dist",
        "hand_pinch_dist", "hand_openness", "cup_dx", "cup_dy", "cup_dist", "mar",
    ):  # fmt: skip
        assert feat(a, name) == pytest.approx(feat(b, name), rel=1e-5, abs=1e-6), name
    assert feat(a, "eye_dist_rel") == pytest.approx(feat(b, "eye_dist_rel"), rel=1e-5)


def test_pure_functions():
    assert normalized_distance(np.array([3.0, 4.0]), np.array([0.0, 0.0]), 5.0) == 1.0
    assert angle_at(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90)
    assert angle_at(np.zeros(2), np.zeros(2), np.array([0.0, 1.0])) is None
    hand = to_px(build_hand_landmarks(SIZE, (100, 300), 50, 2.0, 40), SIZE)
    assert hand_openness(hand) == pytest.approx(2.0)
    flat = np.zeros((21, 2))
    assert hand_openness(flat) is None


# ----------------------------------------------------------------------------- giữ-suy-giảm 0.5 s


def test_hold_decay_linear_for_half_second(fe, cfg):
    assert fe.hold_frames == 10 and cfg.features.hold_max_sec == 0.5 and cfg.video.fps == 20
    r0 = fe.update([], mp_result(face=face_obs(mar=0.5)))
    assert feat(r0, "mar") == pytest.approx(0.5)
    for k in range(1, 10):
        r = fe.update([], mp_result())
        assert r.mask[FACE] == 1 and not r.raw_ok[FACE]
        assert feat(r, "mar") == pytest.approx(0.5 * (1 - k / 10), rel=1e-5)
    r = fe.update([], mp_result())  # tuổi 10 = 0,5 s: hết giữ
    assert r.mask[FACE] == 0
    assert not r.values[GROUP_SLICES["face"]].any()


def test_hold_resets_when_group_returns(fe):
    fe.update([], mp_result(face=face_obs(mar=0.5)))
    for _ in range(4):
        fe.update([], mp_result())
    r = fe.update([], mp_result(face=face_obs(mar=0.2)))
    assert r.raw_ok[FACE] and feat(r, "mar") == pytest.approx(0.2)
    r = fe.update([], mp_result())
    assert feat(r, "mar") == pytest.approx(0.2 * 0.9, rel=1e-5)  # đếm tuổi lại từ đầu


@pytest.mark.parametrize(("fps", "hold"), [(20.0, 10), (10.0, 5), (30.0, 15)])
def test_hold_length_follows_fps(cfg, fps, hold):
    e = FrameFeatureExtractor(cfg, fps=fps)
    assert e.hold_frames == hold
    e.update([], mp_result(face=face_obs()))
    masks = [e.update([], mp_result()).mask[FACE] for _ in range(hold + 2)]
    assert masks == [1] * (hold - 1) + [0] * 3


def test_hold_disabled_when_zero(cfg):
    c = cfg.model_copy(deep=True)
    c.features.hold_max_sec = 0.0
    e = FrameFeatureExtractor(c)
    e.update([], mp_result(face=face_obs()))
    assert e.update([], mp_result()).mask[FACE] == 0


def test_streaming_hold_equals_batch_implementation():
    rng = np.random.default_rng(0)
    for hold in (0, 1, 5, 10):
        for _ in range(20):
            vis = rng.random(60) > 0.5
            vals = rng.normal(size=(60, 3))
            out_b, mask_b = apply_hold_decay(vals, vis, hold)
            g = GroupHold(3, hold)
            for t in range(60):
                v, m = g.update(vals[t] if vis[t] else None)
                assert m == mask_b[t]
                assert np.allclose(v, out_b[t])


# ----------------------------------------------------------------------------- không có mặt/tay


def test_no_detections_at_all_gives_zero_features_and_zero_masks(fe):
    r = fe.update(None, None)
    assert not r.mask.any() and not r.values.any() and not r.raw_ok.any()


def test_empty_frame_with_yolo_ok(fe):
    """Không thấy mặt/tay/pose nhưng YOLO chạy được -> yolo_ok = 1, các nhóm khác = 0."""
    r = fe.update([], mp_result())
    assert list(r.mask) == [1, 0, 0, 0] and not r.values.any()
    assert np.isfinite(r.values).all()


def test_yolo_failure_vs_no_object(fe):
    assert fe.update(None, mp_result(face=face_obs())).mask[YOLO] == 0
    r = fe.update([], mp_result(face=face_obs()))
    assert r.mask[YOLO] == 1 and feat(r, "pill_conf") == 0.0


def test_face_but_no_hand(fe):
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs()))
    assert list(r.mask) == [1, 1, 0, 1]
    assert not r.values[GROUP_SLICES["hand"]].any()


def test_hand_without_face_after_hold_keeps_only_openness(fe, cfg):
    hand = hand_obs(wrist=(MOUTH[0] + IOD, MOUTH[1]))
    fe.update([], mp_result(face=face_obs(), hands=[hand]))
    for _ in range(fe.hold_frames - 1):  # trong thời gian giữ: tham chiếu mặt vẫn dùng được
        r = fe.update([], mp_result(hands=[hand]))
        assert feat(r, "hand_wrist_mouth_dist") == pytest.approx(1.0, abs=1e-5)
        assert r.mask[FACE] == 1
    r = fe.update([], mp_result(hands=[hand]))  # hết giữ
    assert r.mask[FACE] == 0 and r.mask[HAND] == 1
    assert not r.values[MOUTH_REF_IDX].any()  # mọi đặc trưng cần tham chiếu mặt về 0
    assert feat(r, "hand_openness") == pytest.approx(1.5, abs=1e-5)


def test_mouth_reference_features_zero_whenever_face_mask_is_zero(dropout_cfg):
    e = FrameFeatureExtractor(dropout_cfg)
    scene = DemoScene(dropout_cfg.mock)
    mp = MockMediaPipe(dropout_cfg.mock, scene)
    yolo = MockYoloDetector(dropout_cfg.mock, scene)
    frame = np.zeros((480, 640, 3), np.uint8)
    saw_off = False
    for k in range(1600):
        t = k / 20.0
        r = e.update(yolo.detect(frame, t), mp.process(frame, int(round(t * 1000))))
        if r.mask[FACE] == 0:
            saw_off = True
            assert not r.values[MOUTH_REF_IDX].any(), k
    assert saw_off, "kịch bản giả lập phải có đoạn mất mặt để test có nghĩa"


# ----------------------------------------------------------------------------- bất biến mask


def test_mask_invariant_and_schema_over_long_mock_stream(dropout_cfg):
    e = FrameFeatureExtractor(dropout_cfg)
    scene = DemoScene(dropout_cfg.mock)
    mp = MockMediaPipe(dropout_cfg.mock, scene)
    yolo = MockYoloDetector(dropout_cfg.mock, scene)
    frame = np.zeros((480, 640, 3), np.uint8)
    seen_off = np.zeros(4, bool)
    for k in range(2400):
        t = k / 20.0
        r = e.update(yolo.detect(frame, t), mp.process(frame, int(round(t * 1000))))
        assert np.isfinite(r.values).all()
        assert count_mask_violations(r.values, r.mask) == 0
        r.to_schema(k, t)  # pydantic kiểm lại bất biến
        assert r.to_model_vector().shape == (31,)
        seen_off |= r.mask == 0
    assert seen_off.all(), "mỗi nhóm phải có lúc mất để kiểm chứng mask"


# ----------------------------------------------------------------------------- vận tốc


def test_chin_velocity(fe):
    vys = []
    for k in range(4):
        r = fe.update([], mp_result(face=face_obs(chin_shift=5.0 * k)))
        vys.append(feat(r, "chin_vy"))
    assert vys[0] == 0.0  # khung đầu
    assert vys[1:] == pytest.approx([5.0 * 20 / IOD] * 3, abs=1e-5)
    for _ in range(fe.hold_frames + 2):
        fe.update([], mp_result())
    r = fe.update([], mp_result(face=face_obs(chin_shift=500.0)))
    assert feat(r, "chin_vy") == 0.0  # mặt vừa xuất hiện lại -> 0, không nhảy


def test_wrist_speed(fe):
    speeds = []
    for k in range(4):
        hand = hand_obs(wrist=(400.0 + 10.0 * k, 290.0))
        speeds.append(
            feat(fe.update([], mp_result(face=face_obs(), hands=[hand])), "hand_wrist_speed")
        )
    assert speeds[0] == 0.0
    assert speeds[1:] == pytest.approx([10.0 * 20 / IOD] * 3, abs=1e-5)


def test_speed_uses_nearest_previous_wrist_when_hand_choice_switches(fe):
    near, far = (MOUTH[0] + 50, MOUTH[1]), (600.0, 450.0)
    fe.update([], mp_result(face=face_obs(), hands=[hand_obs(wrist=near), hand_obs(wrist=far)]))
    r = fe.update(
        [],
        mp_result(
            face=face_obs(), hands=[hand_obs(wrist=(near[0] + 5, near[1])), hand_obs(wrist=far)]
        ),
    )
    assert feat(r, "hand_wrist_speed") == pytest.approx(5 * 20 / IOD, abs=1e-5)


def test_nearest_hand_is_selected(fe):
    near = hand_obs(wrist=(MOUTH[0] + 1.0 * IOD, MOUTH[1]), openness=1.2, pinch=20)
    far = hand_obs(wrist=(600.0, 450.0), openness=2.0, pinch=40, score=0.99)
    r = fe.update([], mp_result(face=face_obs(), hands=[far, near]))
    assert feat(r, "hand_wrist_mouth_dist") == pytest.approx(1.0, abs=1e-5)
    assert feat(r, "hand_openness") == pytest.approx(1.2, abs=1e-5)


# ----------------------------------------------------------------------------- góc đầu


@pytest.mark.parametrize("pitch", [-60.0, -20.0, 0.0, 15.0, 45.0])
@pytest.mark.parametrize("yaw", [-50.0, 0.0, 30.0])
@pytest.mark.parametrize("roll", [-20.0, 0.0, 25.0])
def test_euler_roundtrip_including_scaled_4x4(pitch, yaw, roll):
    m = np.eye(4)
    m[:3, :3] = rotation_matrix_yxz(pitch, yaw, roll) * 1.7  # tỉ lệ đồng đều
    m[:3, 3] = (1.0, 2.0, -30.0)
    assert euler_yxz_from_matrix(m) == pytest.approx((pitch, yaw, roll), abs=1e-6)


def test_euler_rejects_degenerate_matrix():
    with pytest.raises(ValueError):
        euler_yxz_from_matrix(np.zeros((4, 4)))


def test_head_pose_feature_and_sign_config(cfg):
    e = FrameFeatureExtractor(cfg)
    r = e.update([], mp_result(face=face_obs(pitch=-20.0, yaw=12.0)))
    assert feat(r, "head_pitch") == pytest.approx(-20.0, abs=1e-4)
    assert feat(r, "head_yaw") == pytest.approx(12.0, abs=1e-4)
    c = cfg.model_copy(deep=True)
    c.features.head_pose_sign.pitch = -1.0
    r2 = FrameFeatureExtractor(c).update([], mp_result(face=face_obs(pitch=-20.0, yaw=12.0)))
    assert feat(r2, "head_pitch") == pytest.approx(20.0, abs=1e-4)
    assert feat(r2, "head_yaw") == pytest.approx(12.0, abs=1e-4)


def test_face_without_transform_matrix_is_not_observed(fe):
    face = face_obs()
    face.transform = None
    assert fe.update([], mp_result(face=face)).mask[FACE] == 0


# ----------------------------------------------------------------------------- YOLO


def test_yolo_groups_merge_and_are_relative_to_mouth(fe):
    dets = [
        det(YoloClass.PILL, MOUTH[0] + 100, MOUTH[1] + 50, conf=0.7),
        det(
            YoloClass.CAPSULE, MOUTH[0] - 100, MOUTH[1], conf=0.9
        ),  # gộp pill/capsule: lấy conf lớn nhất
        det(YoloClass.CUP, MOUTH[0], MOUTH[1] + 200, conf=0.6),
        det(YoloClass.PILL_BOTTLE, MOUTH[0] + 300, MOUTH[1] - 100, conf=0.5),
        det(YoloClass.SPOON, MOUTH[0], MOUTH[1], conf=0.99),  # bỏ qua
    ]
    r = fe.update(dets, mp_result(face=face_obs()))
    assert feat(r, "pill_conf") == pytest.approx(0.9)
    assert (feat(r, "pill_dx"), feat(r, "pill_dy")) == pytest.approx((-1.0, 0.0), abs=1e-5)
    assert feat(r, "pill_dist") == pytest.approx(1.0, abs=1e-5)
    assert (feat(r, "cup_dx"), feat(r, "cup_dy"), feat(r, "cup_dist")) == pytest.approx(
        (0.0, 2.0, 2.0), abs=1e-5
    )
    assert (feat(r, "container_dx"), feat(r, "container_dy")) == pytest.approx(
        (3.0, -1.0), abs=1e-5
    )


def test_yolo_relative_features_are_zero_without_face_reference_but_conf_kept(fe):
    r = fe.update([det(YoloClass.CUP, 300, 300, conf=0.8)], mp_result())
    assert feat(r, "cup_conf") == pytest.approx(0.8)
    assert feat(r, "cup_dx") == feat(r, "cup_dy") == feat(r, "cup_dist") == 0.0
    assert r.mask[YOLO] == 1 and r.mask[FACE] == 0


# ----------------------------------------------------------------------------- pose


def test_pose_head_tilt_and_elbow_angle(fe):
    assert head_tilt_deg(np.array([320.0, 300.0]), np.array([[220.0, 400.0], [420.0, 400.0]])) == 0
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs()))
    assert feat(r, "pose_head_tilt") == pytest.approx(0.0, abs=1e-6)
    assert feat(r, "pose_elbow_angle") == pytest.approx(90.0, abs=1e-6)  # tay phải (12,14,16)
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs({0: (420.0, 300.0)})))
    assert feat(r, "pose_head_tilt") == pytest.approx(45.0, abs=1e-6)


def test_pose_arm_chosen_by_wrist_near_mouth_and_wrist_relative_to_face_mouth(fe):
    # tay trái duỗi thẳng nhưng xa miệng; tay phải gập 90 độ, cổ tay gần miệng
    pose = pose_obs({13: (220.0, 500.0), 15: (220.0, 600.0), 16: (MOUTH[0] + 100, MOUTH[1] + 100)})
    r = fe.update([], mp_result(face=face_obs(), pose=pose))
    assert feat(r, "pose_wrist_dx") == pytest.approx(1.0, abs=1e-5)
    assert feat(r, "pose_wrist_dy") == pytest.approx(1.0, abs=1e-5)
    assert feat(r, "pose_elbow_angle") != pytest.approx(180.0)


def test_pose_low_visibility_means_unobserved(fe):
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs(vis={0: 0.1})))
    assert r.mask[POSE] == 0 and not r.values[GROUP_SLICES["pose"]].any()
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs(vis={14: 0.1, 13: 0.1})))
    assert r.mask[POSE] == 0  # không còn tay nào đủ ba điểm


def test_pose_uses_arm_with_visible_points_only(fe):
    r = fe.update([], mp_result(face=face_obs(), pose=pose_obs(vis={15: 0.0})))
    assert r.mask[POSE] == 1  # tay phải vẫn đủ


# ----------------------------------------------------------------------------- tài liệu


def test_every_feature_name_is_produced(fe):
    r = fe.update(
        [
            det(YoloClass.PILL, 400, 300),
            det(YoloClass.CUP, 300, 400),
            det(YoloClass.BLISTER_PACK, 500, 400),
        ],
        mp_result(face=face_obs(mar=0.4, pitch=-5, yaw=3), hands=[hand_obs()], pose=pose_obs()),
    )
    assert len(r.values) == NUM_FEATURES == len(FEATURE_NAMES)
    assert list(r.mask) == [1, 1, 1, 1]
    assert math.isfinite(float(r.values.sum()))
    assert (r.values != 0).sum() >= NUM_FEATURES - 6  # hầu hết đặc trưng có tín hiệu
    assert set(GROUPS) == {"yolo", "face", "hand", "pose"}


def test_build_geometry_helpers_validate_inputs():
    with pytest.raises(ValueError):
        build_hand_landmarks(SIZE, (100, 100), 50, 1.0, 120)  # pinch > 2r
    assert build_face_landmarks(SIZE, CENTER, IOD, 0.3).shape == (478, 3)

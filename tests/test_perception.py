import dataclasses
import logging

import numpy as np
import pytest

from helpers import CENTER, IOD, MOUTH, SIZE, face_obs, hand_obs, mp_result
from medtrack.features.frame_features import FrameFeatureExtractor
from medtrack.perception.mp_extractor import (
    MediaPipeExtractor,
    MockMediaPipe,
    ModelFileMissingError,
    build_face_landmarks,
    build_hand_landmarks,
    build_pose_landmarks,
)
from medtrack.perception.scene import DemoScene
from medtrack.perception.yolo_detector import (
    MockYoloDetector,
    YoloDetector,
    nms,
    tile_origins,
)
from medtrack.schemas import YoloClass

FRAME = np.zeros((480, 640, 3), np.uint8)

# ----------------------------------------------------------------------------- YOLO bọc Ultralytics


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = (np.asarray(a, dtype=float) for a in (xyxy, conf, cls))

    def __len__(self):
        return len(self.conf)


class FakeResult:
    def __init__(self, boxes, names):
        self.boxes, self.names = boxes, names


class FakeModel:
    names = {0: "pill", 1: "cup", 2: "person"}

    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def predict(self, images, **kw):
        self.calls.append((len(images), kw))
        return [FakeResult(self.fn(img), self.names) for img in images]


def _boxes(rows):
    if not rows:
        return FakeBoxes(np.zeros((0, 4)), [], [])
    return FakeBoxes([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


def test_yolo_wrapper_parses_filters_and_clips(cfg):
    rows = [
        ((10, 20, 50, 60), 0.9, 0),  # pill
        ((600, 400, 700, 500), 0.5, 1),  # cup vượt khung -> bị cắt
        ((0, 0, 5, 5), 0.8, 2),  # 'person' không thuộc dự án -> bỏ
        ((1, 1, 4, 4), 1.0000001, 0),  # conf nhích quá 1 -> cắt về 1
    ]
    model = FakeModel(lambda img: _boxes(rows))
    det = YoloDetector(cfg.yolo, model=model)
    out = det.detect(FRAME)
    assert [d.cls for d in out] == [
        YoloClass.PILL,
        YoloClass.PILL,
        YoloClass.CUP,
    ]  # giảm dần theo conf
    assert out[0].conf == 1.0
    cup = out[2]
    assert cup.xyxy == (600.0, 400.0, 640.0, 480.0)
    assert all(0 <= v <= 640 for d in out for v in (d.xyxy[0], d.xyxy[2]))


def test_yolo_wrapper_passes_config_and_batches(cfg):
    c = cfg.model_copy(deep=True)
    c.yolo.imgsz, c.yolo.conf, c.yolo.iou, c.yolo.device = 960, 0.33, 0.45, "cpu"
    model = FakeModel(lambda img: _boxes([]))
    det = YoloDetector(c.yolo, model=model)
    out = det.detect_batch([FRAME, FRAME, FRAME])
    assert out == [[], [], []]  # [] = chạy được nhưng không thấy vật (khác None)
    n, kw = model.calls[0]
    assert n == 3
    assert (kw["imgsz"], kw["conf"], kw["iou"], kw["device"], kw["verbose"]) == (
        960, 0.33, 0.45, "cpu", False,
    )  # fmt: skip
    assert det.last_latency_ms >= 0 and det.last_latency_per_frame_ms <= det.last_latency_ms


def test_yolo_wrapper_accepts_torch_like_tensors(cfg):
    class TorchLike:
        def __init__(self, a):
            self.a = np.asarray(a, dtype=float)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class B:
        xyxy, conf, cls = TorchLike([[1, 2, 30, 40]]), TorchLike([0.7]), TorchLike([1])

        def __len__(self):
            return 1

    out = YoloDetector(cfg.yolo, model=FakeModel(lambda img: B())).detect(FRAME)
    assert out[0].cls == YoloClass.CUP and out[0].xyxy == (1.0, 2.0, 30.0, 40.0)


def test_yolo_weights_without_project_classes_are_rejected(cfg):
    class Coco(FakeModel):
        names = {0: "person", 1: "bicycle"}

    with pytest.raises(ValueError, match="fine-tune"):
        YoloDetector(cfg.yolo, model=Coco(lambda i: _boxes([])))


def test_yolo_weights_missing_some_classes_warn(cfg, caplog):
    with caplog.at_level(logging.WARNING):
        YoloDetector(cfg.yolo, model=FakeModel(lambda i: _boxes([])))
    assert "thiếu các lớp" in caplog.text and "capsule" in caplog.text


def test_tile_origins_cover_image_and_stay_inside():
    for h, w, size, ov in [(800, 1000, 640, 0.2), (480, 640, 640, 0.2), (1080, 1920, 640, 0.25)]:
        origins = tile_origins(h, w, size, ov)
        cover = np.zeros((h, w), bool)
        for x0, y0 in origins:
            assert 0 <= x0 <= max(0, w - size) and 0 <= y0 <= max(0, h - size)
            cover[y0 : y0 + size, x0 : x0 + size] = True
        assert cover.all()
    assert tile_origins(480, 640, 640, 0.2) == [(0, 0)]  # ảnh nhỏ hơn ô: một ô


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]
    assert nms(boxes, np.array([0.5, 0.8, 0.7]), 0.5) == [1, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5) == []


def test_tiling_offsets_boxes_and_merges_duplicates(cfg):
    c = cfg.model_copy(deep=True)
    c.yolo.tiling.enabled = True
    img = np.zeros((800, 1000, 3), np.uint8)
    model = FakeModel(lambda im: _boxes([((10, 10, 50, 50), 0.9, 1)]))  # mọi ảnh: cup ở (10,10)
    out = YoloDetector(c.yolo, model=model).detect(img)
    origins = tile_origins(800, 1000, c.yolo.tiling.slice_size, c.yolo.tiling.overlap_ratio)
    got = sorted((d.xyxy[0], d.xyxy[1]) for d in out)
    assert got == sorted((x0 + 10.0, y0 + 10.0) for x0, y0 in origins)
    # toàn khung (gốc 0,0) trùng ô đầu tiên -> được NMS gộp, không đếm hai lần
    assert len(out) == len(origins)
    n_images = model.calls[0][0]
    assert n_images == len(origins) + 1


def test_tiling_without_full_frame_pass(cfg):
    c = cfg.model_copy(deep=True)
    c.yolo.tiling.enabled, c.yolo.tiling.include_full_frame = True, False
    model = FakeModel(lambda im: _boxes([]))
    YoloDetector(c.yolo, model=model).detect(np.zeros((800, 1000, 3), np.uint8))
    assert model.calls[0][0] == len(tile_origins(800, 1000, 640, 0.2))


# ----------------------------------------------------------------------------- cảnh & mock


def test_scene_is_deterministic_and_cycles_through_actions(cfg):
    a, b = DemoScene(cfg.mock), DemoScene(cfg.mock)
    ts = np.arange(0, 28, 0.05)
    assert [a.state(t) for t in ts] == [b.state(t) for t in ts]
    actions = [a.state(t).action for t in ts[: int(14 / 0.05)]]
    first = [x for i, x in enumerate(actions) if i == 0 or actions[i - 1] != x]
    for needed in ("pick_pill", "pill_to_mouth", "drink_water", "swallow", "open_mouth_check"):
        assert needed in first
    assert first.index("pick_pill") < first.index("pill_to_mouth") < first.index("drink_water")
    assert a.state(3.0).action == a.state(3.0 + cfg.mock.scene_period_sec).action


def test_scene_dropouts_follow_seed(cfg):
    c2 = cfg.model_copy(deep=True)
    c2.mock.seed = 99
    ts = np.arange(0, 600, 0.1)
    d1 = [DemoScene(cfg.mock).state(t).face_visible for t in ts[::20]]
    d2 = [DemoScene(c2.mock).state(t).face_visible for t in ts[::20]]
    assert d1 == [DemoScene(cfg.mock).state(t).face_visible for t in ts[::20]]
    assert d1 != d2


def test_mock_yolo_geometry_is_consistent_with_face(cfg):
    scene = DemoScene(cfg.mock)
    yolo = MockYoloDetector(cfg.mock, scene)
    iod = cfg.mock.geometry.iod_rel_height * 480
    mouth = np.array(
        [cfg.mock.geometry.face_center[0] * 640,
         cfg.mock.geometry.face_center[1] * 480 + cfg.mock.geometry.mouth_dy_iod * iod]
    )  # fmt: skip
    near = far = None
    for t in np.arange(0, 14, 0.05):
        st = scene.state(t)
        if st.action == "pill_to_mouth" and st.pill_near > 0.85 and st.yolo_available:
            near = yolo.detect(FRAME, t)
        if st.action == "pick_pill" and st.yolo_available and far is None:
            far = yolo.detect(FRAME, t)
    pill_near = next(d for d in near if d.cls == YoloClass.PILL)
    pill_far = next(d for d in far if d.cls == YoloClass.PILL)
    dist = lambda d: np.linalg.norm(np.array(d.center) - mouth) / iod  # noqa: E731
    assert dist(pill_near) < 0.4 < 1.0 < dist(pill_far)
    assert all(0 <= d.xyxy[0] <= d.xyxy[2] <= 640 for d in near)


def test_mock_yolo_returns_none_when_unavailable(cfg):
    c = cfg.model_copy(deep=True)
    c.mock.dropout_rate_per_min = {"yolo": 30.0, "face": 0, "hand": 0, "pose": 0}
    c.mock.dropout_length_sec = (0.5, 1.0)
    yolo = MockYoloDetector(c.mock)
    outs = [yolo.detect(FRAME, t) for t in np.arange(0, 120, 0.1)]
    assert any(o is None for o in outs) and any(o is not None for o in outs)
    assert yolo.last_latency_ms >= 0


def test_mock_mediapipe_geometry_gives_expected_features(cfg):
    """Điểm mốc giả lập phải cho đúng MAR/IOD/khoảng cách mà cảnh quy định."""
    scene = DemoScene(cfg.mock)
    mp = MockMediaPipe(cfg.mock, scene)
    fe = FrameFeatureExtractor(cfg)
    checked = 0
    for t in np.arange(0, 14, 0.05):
        st = scene.state(t)
        if not (st.face_visible and st.pose_visible):
            continue
        res = mp.process(FRAME, int(round(t * 1000)))
        r = fe.update([], res)
        assert r.values[0] == 0  # pill_conf = 0 vì không truyền YOLO
        mar = float(r.values[12])
        assert mar == pytest.approx(st.mouth_open, abs=1e-5)
        assert float(r.values[16]) == pytest.approx(cfg.mock.geometry.iod_rel_height, rel=1e-5)
        checked += 1
    assert checked > 100


# ----------------------------------------------------------------------------- MediaPipe thật (API)

mp_vision = pytest.importorskip("mediapipe.tasks.python.vision")


def test_mediapipe_api_surface_matches_what_the_wrapper_uses():
    def names(cls):
        return {f.name for f in dataclasses.fields(cls)}

    tracking = {"min_tracking_confidence"}
    face = {
        "running_mode", "num_faces", "min_face_detection_confidence",
        "min_face_presence_confidence", "output_facial_transformation_matrixes",
    } | tracking  # fmt: skip
    hand = {"num_hands", "min_hand_detection_confidence", "min_hand_presence_confidence"} | tracking
    pose = {"num_poses", "min_pose_detection_confidence", "min_pose_presence_confidence"} | tracking
    assert face <= names(mp_vision.FaceLandmarkerOptions)
    assert hand <= names(mp_vision.HandLandmarkerOptions)
    assert pose <= names(mp_vision.PoseLandmarkerOptions)
    assert "facial_transformation_matrixes" in names(mp_vision.FaceLandmarkerResult)
    assert {"hand_landmarks", "handedness"} <= names(mp_vision.HandLandmarkerResult)
    assert "pose_landmarks" in names(mp_vision.PoseLandmarkerResult)
    assert hasattr(mp_vision.RunningMode, "VIDEO")
    for cls in (mp_vision.FaceLandmarker, mp_vision.HandLandmarker, mp_vision.PoseLandmarker):
        assert callable(cls.detect_for_video) and callable(cls.create_from_options)


def _lms(arr, vis=None):
    from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

    return [
        NormalizedLandmark(x=float(p[0]), y=float(p[1]), z=float(p[2]),
                           visibility=None if vis is None else float(vis[i]))
        for i, p in enumerate(arr)
    ]  # fmt: skip


class FakeLandmarker:
    def __init__(self, result):
        self.result, self.timestamps, self.closed = result, [], False

    def detect_for_video(self, image, ts):
        assert image.width > 0 and image.height > 0  # là mp.Image thật
        self.timestamps.append(ts)
        return self.result

    def close(self):
        self.closed = True


def _fake_trio(with_matrix=True, with_face=True, with_hand=True, with_pose=True):
    from mediapipe.tasks.python.components.containers.category import Category
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarkerResult
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult

    face = face_obs(mar=0.45, pitch=-10, yaw=5)
    fres = FaceLandmarkerResult(
        face_landmarks=[_lms(face.landmarks)] if with_face else [],
        face_blendshapes=[],
        facial_transformation_matrixes=[face.transform] if (with_face and with_matrix) else [],
    )
    hand = hand_obs()
    hres = HandLandmarkerResult(
        handedness=[[Category(index=0, score=0.8, category_name="Left")]] if with_hand else [],
        hand_landmarks=[_lms(hand.landmarks)] if with_hand else [],
        hand_world_landmarks=[],
    )
    pts, vis = build_pose_landmarks(
        SIZE, {0: (320, 300), 9: (300, MOUTH[1]), 10: (340, MOUTH[1]), 11: (220, 400),
               12: (420, 400), 13: (200, 500), 14: (420, 500), 15: (200, 600), 16: (520, 500)},
        CENTER,
    )  # fmt: skip
    pres = PoseLandmarkerResult(
        pose_landmarks=[_lms(pts, vis)] if with_pose else [],
        pose_world_landmarks=[],
        segmentation_masks=None,
    )
    return FakeLandmarker(fres), FakeLandmarker(hres), FakeLandmarker(pres)


def test_real_extractor_converts_real_result_types(cfg):
    trio = _fake_trio()
    ext = MediaPipeExtractor(cfg.mediapipe, landmarkers=trio)
    res = ext.process(FRAME, 100)
    assert res.image_size == (640, 480) and res.face_ok and res.hand_ok and res.pose_ok
    assert res.face.landmarks.shape == (478, 3) and res.face.transform.shape == (4, 4)
    assert res.hands[0].handedness == "Left" and res.hands[0].score == pytest.approx(0.8)
    assert res.pose.visibility.shape == (33,) and (res.pose.visibility == 1.0).all()  # None -> 1.0
    assert set(ext.last_timings) == {"mp_face", "mp_hand", "mp_pose"}
    r = FrameFeatureExtractor(cfg).update([], res)  # đi tiếp vào đặc trưng
    assert float(r.values[12]) == pytest.approx(0.45, abs=1e-5)
    assert float(r.values[13]) == pytest.approx(-10.0, abs=1e-4)
    ext.close()
    assert all(t.closed for t in trio)


def test_real_extractor_reports_absence_flags(cfg):
    ext = MediaPipeExtractor(
        cfg.mediapipe, landmarkers=_fake_trio(with_face=False, with_hand=False, with_pose=False)
    )
    res = ext.process(FRAME, 0)
    assert not (res.face_ok or res.hand_ok or res.pose_ok)
    assert res.face is None and res.hands == [] and res.pose is None


def test_real_extractor_treats_missing_matrix_as_no_face_and_warns_once(cfg, caplog):
    ext = MediaPipeExtractor(cfg.mediapipe, landmarkers=_fake_trio(with_matrix=False))
    with caplog.at_level(logging.WARNING):
        assert ext.process(FRAME, 0).face is None
        assert ext.process(FRAME, 50).face is None
    assert caplog.text.count("không trả ma trận") == 1


def test_real_extractor_enforces_strictly_increasing_timestamps(cfg):
    trio = _fake_trio()
    ext = MediaPipeExtractor(cfg.mediapipe, landmarkers=trio)
    for ts in (100, 100, 90, 250):
        ext.process(FRAME, ts)
    seen = trio[0].timestamps
    assert seen == [100, 101, 102, 250]
    assert all(b > a for a, b in zip(seen, seen[1:], strict=False))


def test_real_extractor_missing_model_file_has_actionable_message(cfg, tmp_path):
    c = cfg.model_copy(deep=True)
    c.mediapipe.face_model_path = str(tmp_path / "nope.task")
    with pytest.raises(ModelFileMissingError, match="nope.task"):
        MediaPipeExtractor(c.mediapipe)


def test_builders_reject_impossible_geometry():
    assert build_face_landmarks(SIZE, CENTER, IOD, 0.2).shape == (478, 3)
    assert build_hand_landmarks(SIZE, (200, 300), 60, 1.5, 30).shape == (21, 3)
    pts, vis = build_pose_landmarks(SIZE, {0: (1, 2)}, CENTER, {0: 0.3})
    assert pts.shape == (33, 3) and vis[0] == 0.3 and vis[1] == 1.0
    assert mp_result().face_ok is False

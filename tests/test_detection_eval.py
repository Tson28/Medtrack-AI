"""Kiểm tra bộ đánh giá phát hiện bằng các trường hợp tính tay và đối chiếu cài đặt ngây thơ."""

import numpy as np
import pytest

from medtrack.config import DetectionEvalConfig
from medtrack.eval.detection import (
    ImageEval,
    box_iou,
    compute_ap,
    evaluate_detections,
    match_detections,
    smooth,
)

NAMES = ["pill", "cup"]
CFG = DetectionEvalConfig()
THR = np.linspace(0.5, 0.95, 10)


def img(gt, dets, name="a"):
    """gt: [(cls, xyxy)], dets: [(cls, conf, xyxy)]."""
    return ImageEval(
        name,
        np.array([g[0] for g in gt], dtype=int),
        np.array([g[1] for g in gt], dtype=float).reshape(-1, 4),
        np.array([d[0] for d in dets], dtype=int),
        np.array([d[1] for d in dets], dtype=float),
        np.array([d[2] for d in dets], dtype=float).reshape(-1, 4),
    )


def run(images, cfg=CFG):
    return evaluate_detections(images, NAMES, cfg)


# ----------------------------------------------------------------------------- phần tử cơ bản


def test_box_iou_known_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert box_iou(a, b)[0] == pytest.approx([1.0, 1 / 3, 0.0], abs=1e-6)
    assert box_iou(np.zeros((0, 4)), b).shape == (0, 3)


def test_compute_ap_known_curves():
    assert compute_ap(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0)
    assert compute_ap(np.array([]), np.array([])) == 0.0
    # recall dừng ở 0,5: AP = 51/101 (51 ngưỡng recall <= 0,5 có precision 1)
    assert compute_ap(np.array([0.5, 0.5]), np.array([1.0, 0.5])) == pytest.approx(51 / 101)


def test_smooth_preserves_length_and_constant():
    y = np.full(1000, 0.7)
    assert smooth(y, 0.1) == pytest.approx(y)
    assert len(smooth(np.arange(1000.0), 0.1)) == 1000


def test_matching_prefers_highest_confidence_and_one_to_one():
    iou = np.array([[0.9, 0.8]])  # một nhãn thật, hai dự đoán (cột đã sắp theo conf giảm)
    res = match_detections(iou, THR)
    assert res[0, 0] == 1 and res[1, 0] == 0  # dự đoán thứ hai là dương tính giả
    assert (res[0] == 1)[:7].all()  # IoU 0,9 đạt đến ngưỡng 0,85


def test_matching_ignore_semantics():
    iou = np.array([[0.9], [0.9]])  # hai nhãn: [thường, bị bỏ qua], một dự đoán
    res = match_detections(iou, THR, ignore=np.array([False, True]))
    assert (res[0] == 1)[:8].all()  # ưu tiên nhãn thường
    only_ignored = match_detections(np.array([[0.0], [0.9]]), THR, ignore=np.array([False, True]))
    assert only_ignored[0, 0] == -1 and only_ignored[0, 9] == 0  # đạt 0,9 nhưng chưa tới 0,95


# ----------------------------------------------------------------------------- chỉ số tổng


def test_perfect_predictions():
    b = (10, 10, 30, 30)
    m = run([img([(0, b)], [(0, 0.9, b)])])["all"]
    assert m.map50 == pytest.approx(1.0) and m.map50_95 == pytest.approx(1.0)
    assert m.precision == pytest.approx(1.0) and m.recall == pytest.approx(1.0)
    assert m.precision_at_conf == pytest.approx(1.0) and m.recall_at_conf == pytest.approx(1.0)
    assert m.per_class["pill"].n_gt == 1 and "cup" not in m.per_class  # lớp không có GT bị loại


def test_no_predictions_gives_zero_not_nan():
    m = run([img([(0, (10, 10, 30, 30))], [])])["all"]
    assert m.map50 == 0.0 and m.map50_95 == 0.0 and m.recall == 0.0


def test_missing_second_object_gives_exact_ap():
    gt = [(0, (0, 0, 10, 10)), (0, (50, 50, 60, 60))]
    dets = [(0, 0.9, (0, 0, 10, 10)), (0, 0.8, (100, 100, 110, 110))]
    m = run([img(gt, dets)])["all"]
    assert m.map50 == pytest.approx(51 / 101)


def test_iou_thresholds_drive_map50_95():
    gt = [(0, (0, 0, 10, 10))]
    det = [(0, 0.9, (0, 0, 10, 6.2))]  # IoU = 0,62: đúng ở 0,50 / 0,55 / 0,60
    m = run([img(gt, det)])["all"]
    assert m.map50 == pytest.approx(1.0)
    assert m.map50_95 == pytest.approx(0.3)


def test_class_mismatch_is_not_a_match():
    b = (0, 0, 10, 10)
    m = run([img([(0, b)], [(1, 0.9, b)])])["all"]
    assert m.map50 == 0.0


def test_duplicate_detection_counts_as_false_positive():
    b = (0, 0, 10, 10)
    m = run([img([(0, b)], [(0, 0.9, b), (0, 0.8, b)])])["all"]
    assert m.map50 == pytest.approx(1.0)  # recall đạt 1 tại hạng 1 nên AP vẫn là 1
    assert m.precision_at_conf == pytest.approx(0.5, abs=1e-6)  # nhưng P tại conf thấp bị kéo xuống


def test_false_positive_before_true_positive_lowers_ap():
    b = (0, 0, 10, 10)
    m = run([img([(0, b)], [(0, 0.9, (50, 50, 60, 60)), (0, 0.8, b)])])["all"]
    assert m.map50 == pytest.approx(0.5)  # precision tại recall 1 là 1/2


def test_predictions_of_classes_without_gt_are_not_penalised():
    b = (0, 0, 10, 10)
    m = run([img([(0, b)], [(0, 0.9, b), (1, 0.99, (50, 50, 60, 60))])])["all"]
    assert m.map50 == pytest.approx(1.0) and set(m.per_class) == {"pill"}


def test_mean_over_classes_with_gt_only():
    b1, b2 = (0, 0, 10, 10), (20, 20, 40, 40)
    ok = run([img([(0, b1), (1, b2)], [(0, 0.9, b1), (1, 0.9, b2)])])["all"]
    assert ok.map50 == pytest.approx(1.0) and ok.per_class["cup"].ap50 == pytest.approx(1.0)
    half = run([img([(0, b1), (1, b2)], [(0, 0.9, b1)])])["all"]
    assert half.map50 == pytest.approx(0.5)
    assert half.per_class["pill"].ap50 == 1.0 and half.per_class["cup"].ap50 == 0.0


# ----------------------------------------------------------------------------- nhóm kích thước


SMALL = (0, 0, 10, 10)  # 100 px^2
MEDIUM = (100, 100, 150, 140)  # 2000 px^2
LARGE = (200, 200, 300, 400)  # 20000 px^2


def test_size_groups_split_by_gt_area():
    gt = [(0, SMALL), (0, MEDIUM), (0, LARGE)]
    dets = [(0, 0.9, SMALL), (0, 0.8, LARGE)]  # bỏ sót vật cỡ vừa
    g = run([img(gt, dets)])
    assert (g["small"].n_gt, g["medium"].n_gt, g["large"].n_gt, g["all"].n_gt) == (1, 1, 1, 3)
    assert g["small"].map50 == pytest.approx(1.0) and g["large"].map50 == pytest.approx(1.0)
    assert g["medium"].map50 == pytest.approx(0.0)
    assert g["all"].map50 == pytest.approx(67 / 101)  # recall dừng ở 2/3


def test_unmatched_detection_outside_size_range_is_ignored():
    gt = [(0, SMALL)]
    dets = [(0, 0.95, LARGE), (0, 0.9, SMALL)]  # dương tính giả to đứng trước
    g = run([img(gt, dets)])
    assert g["small"].map50 == pytest.approx(1.0)  # FP cỡ lớn bị bỏ qua khi xét nhóm small
    assert g["all"].map50 == pytest.approx(0.5)  # nhưng tính trong nhóm all


def test_detection_matched_to_out_of_range_gt_is_ignored():
    g = run([img([(0, SMALL), (0, MEDIUM)], [(0, 0.9, MEDIUM), (0, 0.8, SMALL)])])
    assert g["small"].map50 == pytest.approx(
        1.0
    )  # dự đoán trúng vật cỡ vừa không phải FP của small
    assert g["medium"].map50 == pytest.approx(1.0)


def test_empty_group_has_no_metrics():
    g = run([img([(0, SMALL)], [(0, 0.9, SMALL)])])
    assert g["large"].n_gt == 0 and g["large"].map50 is None and g["large"].per_class == {}


def test_size_group_thresholds_are_configurable():
    cfg = DetectionEvalConfig(size_area_px=(50.0, 150.0))
    g = run([img([(0, SMALL)], [(0, 0.9, SMALL)])], cfg)
    assert g["medium"].n_gt == 1 and g["small"].n_gt == 0  # 100 px^2 nằm trong [50, 150)


# ------------------------------------------------------- đối chiếu cài đặt ngây thơ


def naive_ap(images, cls_id, thr):
    """Cài đặt tham chiếu đơn giản (vòng lặp thuần), cùng giao thức ghép theo ảnh."""
    n_gt = sum(int((im.gt_cls == cls_id).sum()) for im in images)
    entries = []  # (conf, is_tp)
    for im in images:
        gts = [im.gt_xyxy[i] for i in range(len(im.gt_cls)) if im.gt_cls[i] == cls_id]
        used = [False] * len(gts)
        dets = sorted(
            (i for i in range(len(im.det_cls)) if im.det_cls[i] == cls_id),
            key=lambda i: -im.det_conf[i],
        )
        for i in dets:
            best, k = -1.0, -1
            for gi, g in enumerate(gts):
                if used[gi]:
                    continue
                v = box_iou(g[None], im.det_xyxy[i][None])[0, 0]
                if v > best:
                    best, k = v, gi
            hit = k >= 0 and best >= thr
            if hit:
                used[k] = True
            entries.append((im.det_conf[i], hit))
    entries.sort(key=lambda e: -e[0])
    tp = np.cumsum([e[1] for e in entries]) if entries else np.zeros(0)
    ranks = np.arange(1, len(entries) + 1)
    return compute_ap(tp / n_gt, tp / np.maximum(ranks, 1)) if n_gt else None


def random_scene(rng, n_images=12):
    out = []
    for k in range(n_images):
        gt = []
        for _ in range(int(rng.integers(0, 5))):
            x, y = rng.uniform(0, 300, 2)
            w, h = rng.uniform(6, 80, 2)
            gt.append((int(rng.integers(0, 2)), (x, y, x + w, y + h)))
        dets = []
        for c, b in gt:
            if rng.random() < 0.8:
                j = rng.normal(0, 3, 4)
                dets.append(
                    (
                        c if rng.random() < 0.9 else 1 - c,
                        float(rng.random()),
                        tuple(np.array(b) + j),
                    )
                )
        for _ in range(int(rng.integers(0, 3))):
            x, y = rng.uniform(0, 300, 2)
            dets.append((int(rng.integers(0, 2)), float(rng.random()), (x, y, x + 20, y + 20)))
        out.append(img(gt, dets, f"i{k}"))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_matches_naive_reference_on_random_scenes(seed):
    images = random_scene(np.random.default_rng(seed))
    m = run(images)["all"]
    for cname, c in (("pill", 0), ("cup", 1)):
        if cname not in m.per_class:
            assert naive_ap(images, c, 0.5) is None
            continue
        ref50 = naive_ap(images, c, 0.5)
        ref = np.mean([naive_ap(images, c, t) for t in THR])
        assert m.per_class[cname].ap50 == pytest.approx(ref50, abs=1e-9)
        assert m.per_class[cname].ap50_95 == pytest.approx(ref, abs=1e-9)


def test_metrics_are_bounded_and_finite_on_random_scenes():
    for seed in range(5):
        for gm in run(random_scene(np.random.default_rng(100 + seed))).values():
            for v in (gm.map50, gm.map50_95, gm.precision, gm.recall, gm.precision_at_conf):
                assert v is None or (np.isfinite(v) and 0.0 <= v <= 1.0)

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
import cv2  # noqa: E402

from medtrack.data.cvat_to_yolo import parse_cvat_xml, yolo_line_to_xyxy  # noqa: E402
from medtrack.data.splits import SplitAssignment  # noqa: E402
from medtrack.schemas import Detection, YoloClass  # noqa: E402
from medtrack.train.prelabel import (  # noqa: E402
    PrelabelRow,
    RandomBoxDetector,
    image_confidence,
    prelabel_images,
    priority_score,
    select_for_labeling,
)


def d(cls, conf, box=(10, 10, 30, 30)):
    return Detection(cls=YoloClass(cls), conf=conf, xyxy=box)


# ----------------------------------------------------------------------------- điểm bất định


def test_image_confidence_is_weakest_best_per_class():
    dets = [d("pill", 0.9), d("pill", 0.3), d("cup", 0.6), d("cup", 0.2)]
    assert image_confidence(dets, floor=0.05) == pytest.approx(
        0.6
    )  # pill tốt nhất 0,9; cup tốt nhất 0,6
    assert image_confidence([d("pill", 0.9), d("cup", 0.1)], floor=0.05) == pytest.approx(0.1)
    assert image_confidence([d("pill", 0.04)], floor=0.05) is None  # dưới floor coi như không thấy
    assert image_confidence([], 0.05) is None


def test_priority_score_and_empty_policy():
    assert priority_score(0.2, "last") == pytest.approx(0.8)
    assert priority_score(None, "first") == 2.0 and priority_score(None, "last") == -1.0
    assert priority_score(None, "skip") is None
    assert priority_score(0.2, "skip") == pytest.approx(0.8)  # chỉ ảnh rỗng bị ảnh hưởng


def row(name, conf, clip=None, status=""):
    sc = None if conf is None else 1 - conf
    return PrelabelRow(name, clip or name.split("_f")[0], "s", 1, conf, sc, status=status)


def test_selection_orders_by_uncertainty_then_name():
    rows = [row("c_f1", 0.9), row("a_f1", 0.2), row("b_f1", 0.2), row("d_f1", 0.5)]
    chosen = select_for_labeling(rows, budget=3, max_per_clip=3)
    assert [r.image for r in chosen] == ["a_f1", "b_f1", "d_f1"]  # hòa 0,2 -> theo tên
    assert {r.image: r.status for r in rows}["c_f1"] == "over_budget"
    assert [r.rank for r in sorted(rows, key=lambda r: r.rank)] == [1, 2, 3, 4]


def test_selection_caps_frames_per_clip_to_avoid_near_duplicates():
    rows = [row(f"v1_f{i}", 0.1 + 0.01 * i, clip="v1") for i in range(5)] + [
        row("v2_f0", 0.8, clip="v2")
    ]
    chosen = select_for_labeling(rows, budget=4, max_per_clip=2)
    assert [r.image for r in chosen] == ["v1_f0", "v1_f1", "v2_f0"]
    assert {r.image: r.status for r in rows}["v1_f2"] == "clip_cap"


def test_selection_skips_excluded_and_unscored():
    rows = [
        row("a_f1", 0.1, status="excluded:người thuộc tập val"),
        row("b_f1", None),
        row("c_f1", 0.9),
    ]
    chosen = select_for_labeling(rows, budget=5, max_per_clip=5)
    assert [r.image for r in chosen] == ["c_f1"]
    assert rows[0].rank is None and rows[0].status.startswith("excluded")
    assert rows[1].rank is None  # ảnh rỗng với policy skip (score None)


def test_empty_images_are_ranked_by_policy():
    first = [row("a_f1", 0.5), row("e_f1", None)]
    first[1].score = priority_score(None, "first")
    assert [r.image for r in select_for_labeling(first, 2, 2)] == ["e_f1", "a_f1"]
    last = [row("a_f1", 0.5), row("e_f1", None)]
    last[1].score = priority_score(None, "last")
    assert [r.image for r in select_for_labeling(last, 2, 2)] == ["a_f1", "e_f1"]


def test_random_detector_is_seeded(cfg):
    f = np.zeros((100, 120, 3), np.uint8)
    a = [RandomBoxDetector(cfg, seed=3).detect(f) for _ in range(1)]
    b = [RandomBoxDetector(cfg, seed=3).detect(f) for _ in range(1)]
    assert a == b


# ----------------------------------------------------------------------------- toàn bộ luồng tiền gán


class Scripted:
    """Detector giả trả phát hiện theo thứ tự ảnh được gọi."""

    name = "scripted"

    def __init__(self, script):
        self.script, self.i = script, 0

    def detect(self, frame, timestamp_sec=None):
        out = self.script[self.i % len(self.script)]
        self.i += 1
        return out


def make_images(root: Path, names, size=(120, 90)):
    root.mkdir(parents=True, exist_ok=True)
    for n in names:
        cv2.imwrite(str(root / n), np.full((size[1], size[0], 3), 70, np.uint8))
    return root


NAMES = [f"subj_{s:03d}_S1_00_f{k:06d}.png" for s in (1, 2, 3) for k in range(3)]  # 9 ảnh, 3 người


def script9():
    # thứ tự ảnh được sắp theo tên; conf thấp dần để dễ kiểm xếp hạng
    return [
        [d("pill", 0.9), d("cup", 0.8)],  # subj_001 f0: tự tin
        [d("pill", 0.3)],  # f1: chỉ có phát hiện dưới conf=0,25? (0,3 >= 0,25 nên được ghi)
        [d("pill", 0.1)],  # f2: dưới conf, trên floor
        [],  # subj_002 f0: rỗng
        [d("cup", 0.6)],
        [d("cup", 0.4), d("pill", 0.95)],
        [d("hand", 0.2)],
        [d("pill", 0.7)],
        [d("pill", 0.5)],
    ]


def test_prelabel_outputs(tmp_path, cfg):
    imgs = make_images(tmp_path / "imgs", NAMES)
    out = tmp_path / "out"
    res = prelabel_images(imgs, Scripted(script9()), out, cfg, budget=4)
    assert len(res.rows) == 9 and len(res.selected) == 4 and not res.mock
    # nhãn tiền gán: YOLO + cột conf, chỉ hộp có conf >= 0,25
    for ln in (out / "labels_pseudo" / f"{Path(NAMES[0]).stem}.txt").read_text().splitlines():
        assert len(ln.split()) == 6
        yolo_line_to_xyxy(" ".join(ln.split()[:5]), 120, 90)
    n_rows = {
        n: len((out / "labels_pseudo" / f"{Path(n).stem}.txt").read_text().splitlines())
        for n in NAMES
    }
    assert (
        n_rows[NAMES[0]] == 2
        and n_rows[NAMES[2]] == 0
        and n_rows[NAMES[3]] == 0
        and n_rows[NAMES[6]] == 0
    )
    # priority.csv: xếp từ bất định nhất; ảnh rỗng ở cuối (empty_policy mặc định = last)
    with (out / "priority.csv").open(encoding="utf-8", newline="") as fh:
        table = list(csv.DictReader(fh))
    scores = [float(r["score"]) for r in table if r["score"]]
    assert scores == sorted(scores, reverse=True)
    assert table[-1]["image"] == NAMES[3] and float(table[-1]["score"]) == -1.0
    assert [r["status"] for r in table].count("selected") == 4
    top, second = table[0], table[1]
    assert top["image"] == NAMES[2] and float(top["image_conf"]) == pytest.approx(0.1)  # pill 0,1
    assert second["image"] == NAMES[6] and float(second["image_conf"]) == pytest.approx(0.2)  # hand
    # tệp danh sách, bản sao ảnh, XML CHỈ có ảnh được chọn
    chosen = (out / "selected_images.txt").read_text().split()
    assert chosen == res.selected and sorted(
        p.name for p in (out / "selected_images").iterdir()
    ) == sorted(chosen)
    xml = parse_cvat_xml(out / "prelabel_cvat.xml")
    assert sorted(i.basename for i in xml) == sorted(chosen)
    for im in xml:  # hộp trong XML = hộp có conf >= 0,25 của ảnh đó
        n_lines = len(
            (out / "labels_pseudo" / f"{Path(im.basename).stem}.txt").read_text().splitlines()
        )
        assert len(im.boxes) == n_lines
    rep = json.loads((out / "prelabel_report.json").read_text(encoding="utf-8"))
    assert rep["mock"] is False and rep["n_selected"] == 4 and rep["status_counts"]["selected"] == 4


def test_prelabel_excludes_eval_split_subjects(tmp_path, cfg):
    imgs = make_images(tmp_path / "imgs", NAMES)
    splits = SplitAssignment(seed=0, train=["subj_001"], val=["subj_002"], test=["subj_003"])
    res = prelabel_images(imgs, Scripted(script9()), tmp_path / "o", cfg, budget=9, splits=splits)
    assert {n.split("_S1")[0] for n in res.selected} == {"subj_001"}
    st = {r.image: r.status for r in res.rows}
    assert (
        st[NAMES[3]] == "excluded:người thuộc tập val"
        and st[NAMES[6]] == "excluded:người thuộc tập test"
    )


def test_prelabel_new_subjects_stay_eligible_and_unknown_subject_is_excluded(tmp_path, cfg):
    names = [*NAMES[:3], "weird_name.png"]
    imgs = make_images(tmp_path / "imgs", names)
    splits = SplitAssignment(seed=0, train=["subj_009"], val=["subj_002"], test=["subj_003"])
    res = prelabel_images(imgs, Scripted(script9()), tmp_path / "o", cfg, budget=9, splits=splits)
    st = {r.image: r.status for r in res.rows}
    assert st[NAMES[0]] == "selected"  # subj_001 chưa có trong splits: người mới, đủ điều kiện
    assert st["weird_name.png"].startswith("excluded:không rõ mã người")


def test_prelabel_skips_already_labeled_and_empty_skip_policy(tmp_path, cfg):
    imgs = make_images(tmp_path / "imgs", NAMES)
    c = cfg.model_copy(deep=True)
    c.active_learning.empty_policy = "skip"
    res = prelabel_images(
        imgs, Scripted(script9()), tmp_path / "o", c, budget=20, already_labeled={NAMES[0]}
    )
    assert NAMES[0] not in {r.image for r in res.rows}
    empties = [r for r in res.rows if r.score is None]
    assert empties and all(r.status == "empty_skip" for r in empties)
    assert not {r.image for r in empties} & set(res.selected)


def test_prelabel_mock_is_flagged(tmp_path, cfg):
    imgs = make_images(tmp_path / "imgs", NAMES)
    det = RandomBoxDetector(cfg, seed=0)
    res = prelabel_images(imgs, det, tmp_path / "o", cfg, budget=3)
    assert res.mock
    rep = json.loads((tmp_path / "o" / "prelabel_report.json").read_text(encoding="utf-8"))
    assert rep["mock"] is True and "GIẢ LẬP" in rep["warning"]
    with (tmp_path / "o" / "priority.csv").open(encoding="utf-8", newline="") as fh:
        assert {r["mock"] for r in csv.DictReader(fh)} == {"True"}


def test_prelabel_errors_and_warnings(tmp_path, cfg):
    with pytest.raises(FileNotFoundError):
        prelabel_images(tmp_path / "empty", Scripted([[]]), tmp_path / "o", cfg)
    imgs = make_images(tmp_path / "imgs", NAMES[:2])
    (imgs / "broken.png").write_bytes(b"junk")
    res = prelabel_images(imgs, Scripted([[d("pill", 0.9)]]), tmp_path / "o", cfg)
    assert any("broken.png" in w for w in res.warnings) and len(res.rows) == 2

    class Failing:
        name = "failing"

        def detect(self, frame, timestamp_sec=None):
            return None

    res2 = prelabel_images(imgs, Failing(), tmp_path / "o2", cfg)
    assert any("không chạy được" in w for w in res2.warnings)

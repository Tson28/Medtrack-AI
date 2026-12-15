import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from medtrack.data.cvat_to_yolo import (  # noqa: E402
    CvatFormatError,
    convert_cvat_to_yolo,
    ellipse_aabb,
    load_subject_map,
    parse_cvat_xml,
    polygon_aabb,
    rotated_box_aabb,
    subject_of,
    validate_yolo_dataset,
    write_cvat_xml,
    xyxy_to_yolo_line,
    yolo_line_to_xyxy,
)
from medtrack.data.mini_detection import make_mini_dataset  # noqa: E402
from medtrack.data.splits import read_splits  # noqa: E402

LABELS = ["pill", "capsule", "blister_pack", "pill_bottle", "cup", "spoon", "straw", "hand"]


def build(tmp: Path, spec: dict, size=(100, 80), xml_name="a.xml"):
    """spec: {tên ảnh: [(nhãn, xyxy), ...]} -> (thư mục ảnh, đường dẫn XML)."""
    img_dir = tmp / "imgs"
    img_dir.mkdir(exist_ok=True)
    entries = []
    for name, boxes in spec.items():
        cv2.imwrite(str(img_dir / name), np.full((size[1], size[0], 3), 90, np.uint8))
        entries.append((name, size[0], size[1], boxes))
    xml = tmp / xml_name
    write_cvat_xml(xml, entries, LABELS)
    return img_dir, xml


def spec6(prefix="subj"):
    """6 người, mỗi người 2 ảnh, đủ để chia train/val/test."""
    out = {}
    for s in range(6):
        for k in range(2):
            out[f"{prefix}_{s:03d}_S1_00_f{k:06d}.png"] = [
                ("pill", (10, 10, 30, 30)),
                ("cup", (40, 20, 80, 70)),
            ]
    return out


# ----------------------------------------------------------------------------- hình học


def test_rotated_box_aabb():
    assert rotated_box_aabb(0, 0, 10, 20, 0) == pytest.approx((0, 0, 10, 20))
    assert rotated_box_aabb(0, 0, 10, 20, 90) == pytest.approx(
        (-5, 5, 15, 15)
    )  # đổi chỗ rộng/cao quanh tâm
    s = rotated_box_aabb(0, 0, 10, 10, 45)
    assert (s[2] - s[0]) == pytest.approx(10 * math.sqrt(2)) and (s[0] + s[2]) / 2 == pytest.approx(
        5
    )
    assert rotated_box_aabb(3, 4, 40, 20, 30) == pytest.approx(rotated_box_aabb(3, 4, 40, 20, -30))


def test_ellipse_and_polygon_aabb():
    assert ellipse_aabb(50, 40, 10, 5, 0) == pytest.approx((40, 35, 60, 45))
    assert ellipse_aabb(50, 40, 10, 5, 90) == pytest.approx((45, 30, 55, 50))
    assert polygon_aabb("10,20;30,5;25,40") == (10.0, 5.0, 30.0, 40.0)
    with pytest.raises(CvatFormatError):
        polygon_aabb("10;20")


def test_yolo_line_roundtrip_and_known_value():
    assert (
        xyxy_to_yolo_line(0, (10, 20, 50, 60), 100, 200) == "0 0.300000 0.200000 0.400000 0.200000"
    )
    cls, box = yolo_line_to_xyxy("3 0.300000 0.200000 0.400000 0.200000", 100, 200)
    assert cls == 3 and box == pytest.approx((10, 20, 50, 60))
    for bad in (
        "0 0.5 0.5 0.1",
        "1.5 0.5 0.5 0.1 0.1",
        "-1 0.5 0.5 0.1 0.1",
        "0 nan 0.5 0.1 0.1",
        "a b c d e",
    ):
        with pytest.raises(ValueError):
            yolo_line_to_xyxy(bad, 100, 100)


# ----------------------------------------------------------------------------- đọc XML


OFFICIAL_STYLE = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><id>7</id><n>t</n><size>2</size><mode>annotation</mode></task></meta>
  <image id="0" name="subj_001_f000001.png" width="100" height="80">
    <box label="pill" occluded="1" source="manual" xtl="10.5" ytl="10" xbr="20.5" ybr="30" z_order="0">
      <attribute name="color">white</attribute>
    </box>
    <box label="cup" occluded="0" xtl="40" ytl="20" xbr="60" ybr="40" rotation="90" z_order="0"/>
    <polygon label="hand" points="1,1;20,1;20,30" occluded="0" z_order="0"/>
    <polyline label="x" points="1,1;2,2" occluded="0" z_order="0"/>
    <tag label="good" source="manual"/>
    <mask label="x" rle="1,2" left="0" top="0" width="3" height="3" occluded="0" z_order="0"/>
  </image>
  <image id="1" name="dir/subj_002_f000001.png" width="100" height="80"></image>
</annotations>
"""


def test_parse_official_style_xml(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text(OFFICIAL_STYLE, encoding="utf-8")
    imgs = parse_cvat_xml(p)
    assert [i.basename for i in imgs] == ["subj_001_f000001.png", "subj_002_f000001.png"]
    a = imgs[0]
    assert len(a.boxes) == 2 and a.boxes[0].occluded and not a.boxes[1].occluded
    assert a.boxes[0].xyxy == (10.5, 10.0, 20.5, 30.0)
    assert a.boxes[1].xyxy == pytest.approx(
        (40 + 10 - 10, 20 + 10 - 10, 60, 40) if False else (40, 20, 60, 40)
    )
    assert dict(a.skipped) == {"polygon": 1, "polyline": 1, "tag": 1, "mask": 1}
    assert imgs[1].boxes == []
    withpoly = parse_cvat_xml(p, polygons_as_boxes=True)[0]
    assert [b.shape for b in withpoly.boxes] == ["box", "box", "polygon"]
    assert withpoly.boxes[2].xyxy == (1.0, 1.0, 20.0, 30.0)


def test_rotated_box_in_xml_becomes_enclosing_box(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text(
        '<annotations><image id="0" name="a.png" width="100" height="100">'
        '<box label="pill" xtl="40" ytl="40" xbr="60" ybr="50" rotation="90"/></image></annotations>',
        encoding="utf-8",
    )
    assert parse_cvat_xml(p)[0].boxes[0].xyxy == pytest.approx((45, 35, 55, 55))


@pytest.mark.parametrize(
    ("xml", "msg"),
    [
        ("<annotations><track id='0' label='x'/></annotations>", "track"),
        ("<foo/>", "annotations"),
        ("<annotations><image id='0' width='1' height='1'/></annotations>", "name"),
        ("<annotations><image name='a' width='1'/></annotations>", "height"),
        (
            "<annotations><image name='a' width='9' height='9'><box label='x' xtl='1'/></image></annotations>",
            "ytl",
        ),
        ("<annotations><image name='a'", "hỏng"),
    ],
)
def test_parse_rejects_bad_xml(tmp_path, xml, msg):
    p = tmp_path / "bad.xml"
    p.write_text(xml, encoding="utf-8")
    with pytest.raises(CvatFormatError, match=msg):
        parse_cvat_xml(p)


def test_writer_output_is_readable_back(tmp_path):
    entries = [("a.png", 100, 80, [("pill", (1.5, 2.5, 20.0, 30.0))]), ("b.png", 100, 80, [])]
    write_cvat_xml(tmp_path / "w.xml", entries, LABELS)
    back = parse_cvat_xml(tmp_path / "w.xml")
    assert back[0].boxes[0].xyxy == pytest.approx((1.5, 2.5, 20.0, 30.0)) and back[1].boxes == []


# ----------------------------------------------------------------------------- chuyển đổi


def test_convert_mini_dataset_end_to_end(tmp_path, cfg):
    img, xml, n_boxes = make_mini_dataset(tmp_path / "raw", cfg)
    out = tmp_path / "yolo"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    assert res.ok and res.written and res.n_images == 18 and res.n_boxes == n_boxes
    assert sum(s["images"] for s in res.per_split.values()) == 18
    assert res.per_split["train"]["images"] > res.per_split["val"]["images"] >= 1
    # mọi ảnh có tệp nhãn tương ứng, kể cả ảnh nền (tệp rỗng)
    for split in ("train", "val", "test"):
        for im in (out / "images" / split).iterdir():
            assert (out / "labels" / split / f"{im.stem}.txt").is_file()
    assert res.n_background >= 1
    assert sum(1 for p in (out / "labels").rglob("*.txt") if not p.read_text()) == res.n_background
    # nhãn khớp với XML (đổi ngược về pixel)
    truth = {i.basename: i for i in parse_cvat_xml(xml)}
    for lp in (out / "labels").rglob("*.txt"):
        gt = truth[lp.stem + ".png"]
        rows = [yolo_line_to_xyxy(ln, gt.width, gt.height) for ln in lp.read_text().splitlines()]
        got = np.array(sorted(b for _, b in rows)).reshape(-1, 4)
        want = np.array(sorted(b.xyxy for b in gt.boxes)).reshape(-1, 4)
        np.testing.assert_allclose(got, want, atol=0.01)
        assert sorted(LABELS[c] for c, _ in rows) == sorted(b.label for b in gt.boxes)
    report = json.loads((out / "conversion_report.json").read_text(encoding="utf-8"))
    assert report["n_boxes"] == n_boxes and report["sources"] == ["annotations.xml"]


def test_data_yaml_matches_ultralytics_layout(tmp_path, cfg):
    import yaml

    img, xml, _ = make_mini_dataset(tmp_path / "raw", cfg)
    out = tmp_path / "yolo"
    convert_cvat_to_yolo([xml], img, out, cfg)
    doc = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert "path" not in doc  # gốc dataset = thư mục chứa data.yaml (đã kiểm với check_det_dataset)
    assert (
        doc["train"] == "images/train"
        and doc["val"] == "images/val"
        and doc["test"] == "images/test"
    )
    assert doc["names"] == dict(enumerate(LABELS))  # thứ tự lớp cố định theo yolo.classes
    assert (out / doc["train"]).is_dir()


def test_split_by_subject_no_leakage(tmp_path, cfg):
    img, xml, _ = make_mini_dataset(tmp_path / "raw", cfg)
    out = tmp_path / "yolo"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    split = read_splits(out / "splits.json")
    split.assert_disjoint()
    where: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        for im in (out / "images" / sp).iterdir():
            where.setdefault(im.name.split("_S1")[0], set()).add(sp)
    assert all(len(v) == 1 for v in where.values())  # mọi ảnh của một người cùng một tập
    assert {k: next(iter(v)) for k, v in where.items()} == split.subject_to_split()
    assert res.splits is not None


def test_unknown_label_is_error_and_nothing_written(tmp_path, cfg):
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [("Pill", (10, 10, 30, 30))]
    img, xml = build(tmp_path, spec)
    out = tmp_path / "o"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    assert not res.ok and any("'Pill'" in e for e in res.errors) and not res.written
    assert not out.exists()


def test_label_alias_fixes_spelling(tmp_path, cfg):
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [("Pill", (10, 10, 30, 30))]
    img, xml = build(tmp_path, spec)
    c = cfg.model_copy(deep=True)
    c.yolo_data.label_aliases = {"Pill": "pill"}
    assert convert_cvat_to_yolo([xml], img, tmp_path / "o", c).ok


def test_missing_image_and_size_mismatch_and_corrupt_image(tmp_path, cfg):
    img, xml = build(tmp_path, spec6())
    (img / "subj_000_S1_00_f000000.png").unlink()
    cv2.imwrite(
        str(img / "subj_001_S1_00_f000000.png"), np.zeros((50, 50, 3), np.uint8)
    )  # sai kích thước
    (img / "subj_002_S1_00_f000000.png").write_bytes(b"not an image")
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg)
    msgs = " | ".join(res.errors)
    assert (
        "Thiếu tệp ảnh" in msgs and "kích thước thật 50x50" in msgs and "Không đọc được ảnh" in msgs
    )
    assert not (tmp_path / "o").exists()


def test_degenerate_box_is_error(tmp_path, cfg):
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [("pill", (10, 10, 10.5, 30))]
    img, xml = build(tmp_path, spec)
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg)
    assert any("quá nhỏ" in e for e in res.errors)


def test_box_outside_image_is_clipped_with_warning(tmp_path, cfg):
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [("pill", (-20, 10, 30, 30)), ("cup", (60, 20, 130, 70))]
    img, xml = build(tmp_path, spec)
    out = tmp_path / "o"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    assert res.ok and any("tràn khỏi ảnh" in w for w in res.warnings)
    lp = next((out / "labels").rglob("subj_000_S1_00_f000000.txt"))
    for ln in lp.read_text().splitlines():
        _, (x1, y1, x2, y2) = yolo_line_to_xyxy(ln, 100, 80)
        assert x1 >= -1e-3 and x2 <= 100 + 1e-3 and y2 <= 80 + 1e-3


def test_duplicate_boxes_are_removed_with_warning(tmp_path, cfg):
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [
        ("pill", (10, 10, 30, 30)),
        ("pill", (10, 10, 30.3, 30)),
        ("cup", (10, 10, 30, 30)),
    ]
    img, xml = build(tmp_path, spec)
    out = tmp_path / "o"
    res = convert_cvat_to_yolo([xml], img, out, cfg)
    assert res.ok and any("hộp trùng" in w for w in res.warnings)
    lp = next((out / "labels").rglob("subj_000_S1_00_f000000.txt"))
    assert sorted(ln.split()[0] for ln in lp.read_text().splitlines()) == [
        "0",
        "4",
    ]  # pill một lần, cup còn


def test_unsupported_shapes_are_reported(tmp_path, cfg):
    img, xml = build(tmp_path, spec6())
    text = xml.read_text(encoding="utf-8").replace(
        "</image>", '<polyline label="pill" points="1,1;2,2" occluded="0"/></image>', 1
    )
    xml.write_text(text, encoding="utf-8")
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg)
    assert res.skipped_shapes == {"polyline": 1} and any("polyline" in w for w in res.warnings)


def test_subject_must_be_determinable_not_guessed(tmp_path, cfg):
    spec = spec6()
    spec["weird_name.png"] = [("pill", (10, 10, 30, 30))]
    img, xml = build(tmp_path, spec)
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg)
    assert any("mã người" in e for e in res.errors) and not res.written
    csv_path = tmp_path / "map.csv"
    csv_path.write_text("image,subject_id\nweird_name.png,subj_099\n", encoding="utf-8")
    mapping = load_subject_map(csv_path)
    assert subject_of("weird_name.png", cfg.yolo_data.subject_regex, mapping) == "subj_099"
    assert convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg, subject_map=mapping).ok


def test_too_few_subjects_cannot_be_split(tmp_path, cfg):
    spec = {f"subj_00{s}_f000001.png": [("pill", (10, 10, 30, 30))] for s in range(2)}
    img, xml = build(tmp_path, spec)
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg)
    assert not res.ok and any("Không chia được" in e for e in res.errors)


def test_dry_run_writes_nothing(tmp_path, cfg):
    img, xml = build(tmp_path, spec6())
    res = convert_cvat_to_yolo([xml], img, tmp_path / "o", cfg, dry_run=True)
    assert res.ok and not res.written and not (tmp_path / "o").exists() and res.n_images == 12


# ----------------------------------------------------------------------------- nhiều vòng


def _round2(tmp_path, ids):
    spec = {
        f"subj_{s:03d}_S1_00_f{k:06d}.png": [("pill", (10, 10, 30, 30))]
        for s in ids
        for k in range(2)
    }
    return (
        build(tmp_path / "r2", spec, xml_name="b.xml")
        if (tmp_path / "r2").mkdir(exist_ok=True) is None
        else None
    )


def test_existing_subjects_never_move_between_rounds(tmp_path, cfg):
    img1, xml1 = build(tmp_path, spec6())
    out = tmp_path / "o"
    assert convert_cvat_to_yolo([xml1], img1, out, cfg).ok
    before = read_splits(out / "splits.json").subject_to_split()
    img2, xml2 = _round2(tmp_path, [0, 1, 6, 7, 8, 9])  # 0, 1 đã có; 6-9 mới
    res = convert_cvat_to_yolo([xml2], img2, out, cfg, on_duplicate="newest")
    assert res.ok, res.errors
    after = read_splits(out / "splits.json").subject_to_split()
    assert {k: after[k] for k in before} == before  # không ai bị chuyển tập
    assert set(after) - set(before) == {"subj_006", "subj_007", "subj_008", "subj_009"}
    assert validate_yolo_dataset(out, cfg).ok


def test_new_subjects_forced_to_train_for_active_learning(tmp_path, cfg):
    img1, xml1 = build(tmp_path, spec6())
    out = tmp_path / "o"
    convert_cvat_to_yolo([xml1], img1, out, cfg)
    img2, xml2 = _round2(tmp_path, [6, 7, 8, 9, 10, 11])
    res = convert_cvat_to_yolo([xml2], img2, out, cfg, new_subject_split="train")
    assert res.ok
    sp = read_splits(out / "splits.json")
    assert {f"subj_{i:03d}" for i in range(6, 12)} <= set(sp.train)


def test_auto_assignment_of_new_subjects_is_deterministic(tmp_path, cfg):
    outs = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        img1, xml1 = build(root, spec6())
        out = root / "o"
        convert_cvat_to_yolo([xml1], img1, out, cfg)
        img2, xml2 = _round2(root, list(range(6, 16)))
        convert_cvat_to_yolo([xml2], img2, out, cfg)
        outs.append((out / "splits.json").read_text())
    assert outs[0] == outs[1]


def test_duplicate_image_policies(tmp_path, cfg):
    img, xml = build(tmp_path, spec6())
    out = tmp_path / "o"
    assert convert_cvat_to_yolo([xml], img, out, cfg).ok
    again = convert_cvat_to_yolo([xml], img, out, cfg)  # mặc định error
    assert not again.ok and any("đã có" in e for e in again.errors)
    assert convert_cvat_to_yolo([xml], img, out, cfg, on_duplicate="skip").ok
    assert convert_cvat_to_yolo([xml], img, out, cfg, on_duplicate="newest").ok
    two_xml = convert_cvat_to_yolo(
        [xml, xml], img, tmp_path / "o2", cfg
    )  # trùng ngay trong lần chạy
    assert not two_xml.ok and any("trùng tên" in e for e in two_xml.errors)


def test_newest_overwrites_labels(tmp_path, cfg):
    img, xml = build(tmp_path, spec6())
    out = tmp_path / "o"
    convert_cvat_to_yolo([xml], img, out, cfg)
    spec = spec6()
    spec["subj_000_S1_00_f000000.png"] = [("cup", (5, 5, 50, 50))]
    img2, xml2 = build(tmp_path / "x", spec) if (tmp_path / "x").mkdir() is None else (None, None)
    convert_cvat_to_yolo([xml2], img2, out, cfg, on_duplicate="newest")
    lp = next((out / "labels").rglob("subj_000_S1_00_f000000.txt"))
    assert [ln.split()[0] for ln in lp.read_text().splitlines()] == ["4"]


# ----------------------------------------------------------------------------- kiểm tra dataset


@pytest.fixture()
def dataset(tmp_path, cfg):
    img, xml, _ = make_mini_dataset(tmp_path / "raw", cfg)
    out = tmp_path / "yolo"
    convert_cvat_to_yolo([xml], img, out, cfg)
    return out


def _first_label(root, split="train", with_boxes=True):
    for lp in sorted((root / "labels" / split).glob("*.txt")):
        if (lp.read_text().strip() != "") == with_boxes:
            return lp
    raise AssertionError("không có nhãn phù hợp")


def test_clean_dataset_validates(dataset, cfg):
    rep = validate_yolo_dataset(dataset, cfg)
    assert rep.ok, rep.format()
    st = rep.stats["splits"]
    assert st["train"]["images"] + st["val"]["images"] + st["test"]["images"] == 18
    assert set(st["train"]["size_counts"]) == {"small", "medium", "large"}
    assert st["train"]["size_counts"]["small"] > 0  # có vật nhỏ (pill)


@pytest.mark.parametrize(
    ("bad_line", "needle"),
    [
        ("0 0.5 0.5 0.1", "5 cột"),
        ("9 0.5 0.5 0.1 0.1", "ngoài phạm vi"),
        ("0.5 0.5 0.5 0.1 0.1", "số nguyên"),
        ("0 1.5 0.5 0.1 0.1", "ngoài [0, 1]"),
        ("0 0.5 0.5 0.0 0.1", "bằng 0"),
        ("0 0.5 0.5 0.001 0.001", "nhỏ hơn"),
        ("0 abc 0.5 0.1 0.1", "float"),
    ],
)
def test_invalid_label_lines_are_errors(dataset, cfg, bad_line, needle):
    lp = _first_label(dataset)
    lp.write_text(lp.read_text() + bad_line + "\n", encoding="utf-8")
    rep = validate_yolo_dataset(dataset, cfg)
    assert not rep.ok and any(needle in e for e in rep.errors), rep.errors


def test_silent_ultralytics_behaviours_are_flagged(dataset, cfg):
    lp = _first_label(dataset)
    first = lp.read_text().splitlines()[0]
    lp.write_text(lp.read_text() + first + "\n", encoding="utf-8")  # dòng trùng
    (dataset / "labels" / "train" / "orphan.txt").write_text("", encoding="utf-8")
    next((dataset / "labels" / "val").glob("*.txt")).unlink()
    rep = validate_yolo_dataset(dataset, cfg)
    w = " | ".join(rep.warnings)
    assert "dòng trùng hoàn toàn" in w and "không có ảnh tương ứng" in w and "thiếu tệp nhãn" in w


def test_image_in_wrong_split_dir_is_a_leak(dataset, cfg):
    victim = sorted((dataset / "images" / "val").iterdir())[0]
    shutil.move(str(victim), str(dataset / "images" / "train" / victim.name))
    lp = dataset / "labels" / "val" / f"{victim.stem}.txt"
    shutil.move(str(lp), str(dataset / "labels" / "train" / lp.name))
    rep = validate_yolo_dataset(dataset, cfg)
    assert not rep.ok and any("RÒ RỈ" in e for e in rep.errors)


def test_tampered_splits_json_is_detected(dataset, cfg):
    p = dataset / "splits.json"
    d = json.loads(p.read_text())
    d["test"].append(d["train"][0])
    p.write_text(json.dumps(d))
    assert any("splits.json" in e for e in validate_yolo_dataset(dataset, cfg).errors)


def test_data_yaml_problems(dataset, cfg):
    import yaml

    p = dataset / "data.yaml"
    doc = yaml.safe_load(p.read_text())
    doc["names"] = {0: "cup", 1: "pill"}  # sai thứ tự/thiếu lớp
    p.write_text(yaml.safe_dump(doc))
    assert any("không khớp yolo.classes" in e for e in validate_yolo_dataset(dataset, cfg).errors)
    p.unlink()
    assert any("Thiếu data.yaml" in e for e in validate_yolo_dataset(dataset, cfg).errors)


def test_corrupt_image_and_empty_split(dataset, cfg):
    next((dataset / "images" / "train").iterdir()).write_bytes(b"junk")
    assert any("ảnh hỏng" in e for e in validate_yolo_dataset(dataset, cfg).errors)
    shutil.rmtree(dataset / "images" / "val")
    assert any("val rỗng" in e for e in validate_yolo_dataset(dataset, cfg).errors)


def test_image_without_subject_is_error(dataset, cfg):
    victim = next((dataset / "images" / "train").iterdir())
    victim.rename(victim.with_name("mystery.png"))
    (dataset / "labels" / "train" / f"{victim.stem}.txt").rename(
        dataset / "labels" / "train" / "mystery.txt"
    )
    assert any("mã người" in e for e in validate_yolo_dataset(dataset, cfg).errors)

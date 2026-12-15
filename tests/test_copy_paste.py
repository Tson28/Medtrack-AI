import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from medtrack.data.cvat_to_yolo import (  # noqa: E402
    iou_xyxy,
    subject_of,
    validate_yolo_dataset,
    yolo_line_to_xyxy,
)
from medtrack.train.copy_paste import (  # noqa: E402
    MANIFEST,
    copy_paste_augment,
    feather_alpha,
    remove_generated,
)


def tree_hash(root: Path, sub: str) -> str:
    h = hashlib.sha256()
    for p in sorted((root / sub).rglob("*")):
        if p.is_file():
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def test_feather_alpha_shape_and_range():
    a = feather_alpha(10, 20, 3)
    assert a.shape == (10, 20) and a.min() > 0 and a.max() == 1.0
    assert a[5, 10] == 1.0 and a[0, 0] < a[2, 2] <= 1.0 and a[0, 10] < a[5, 10]
    assert feather_alpha(4, 4, 0).shape == (4, 4)  # feather 0 không gây chia cho 0


def test_creates_train_only_valid_images(mini_ds, cfg):
    before = {
        s: tree_hash(mini_ds, f"images/{s}") + tree_hash(mini_ds, f"labels/{s}")
        for s in ("val", "test")
    }
    n_train_before = len(list((mini_ds / "images" / "train").iterdir()))
    res = copy_paste_augment(mini_ds, cfg, n_new=10, seed=1)
    assert res.n_created > 0 and res.n_pasted >= res.n_created
    assert len(list((mini_ds / "images" / "train").iterdir())) == n_train_before + res.n_created
    after = {
        s: tree_hash(mini_ds, f"images/{s}") + tree_hash(mini_ds, f"labels/{s}")
        for s in ("val", "test")
    }
    assert before == after  # val/test không bị đụng tới (chống rò rỉ)
    rep = validate_yolo_dataset(mini_ds, cfg)
    assert rep.ok, rep.format()  # nhãn mới hợp lệ và không nằm sai tập


def test_pasted_boxes_are_added_and_do_not_cover_existing_ones(mini_ds, cfg):
    res = copy_paste_augment(mini_ds, cfg, n_new=12, seed=2)
    assert res.created
    for name in res.created:
        stem = Path(name).stem
        bg_stem = stem.rsplit("_cp", 1)[0]
        im = cv2.imread(str(mini_ds / "images" / "train" / name))
        h, w = im.shape[:2]
        new = [
            yolo_line_to_xyxy(ln, w, h)
            for ln in (mini_ds / "labels" / "train" / f"{stem}.txt").read_text().splitlines()
        ]
        old = [
            yolo_line_to_xyxy(ln, w, h)
            for ln in (mini_ds / "labels" / "train" / f"{bg_stem}.txt").read_text().splitlines()
        ]
        assert len(new) > len(old)
        added = new[len(old) :]
        assert all(c in (0, 1) for c, _ in added)  # chỉ dán pill/capsule
        for _, b in added:
            assert all(iou_xyxy(b, ob) <= 0.05 + 1e-6 for _, ob in old)
        assert subject_of(name, cfg.yolo_data.subject_regex) == subject_of(
            bg_stem + ".png", cfg.yolo_data.subject_regex
        )


def test_pixels_actually_change_inside_pasted_box(mini_ds, cfg):
    res = copy_paste_augment(mini_ds, cfg, n_new=6, seed=3)
    name = res.created[0]
    stem = Path(name).stem
    bg_stem = stem.rsplit("_cp", 1)[0]
    new = cv2.imread(str(mini_ds / "images" / "train" / name)).astype(int)
    bg = cv2.imread(str(next((mini_ds / "images" / "train").glob(f"{bg_stem}.*")))).astype(int)
    assert np.abs(new - bg).sum() > 0
    h, w = new.shape[:2]
    old_n = len((mini_ds / "labels" / "train" / f"{bg_stem}.txt").read_text().splitlines())
    rows = (mini_ds / "labels" / "train" / f"{stem}.txt").read_text().splitlines()[old_n:]
    _, (x1, y1, x2, y2) = yolo_line_to_xyxy(rows[0], w, h)
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    assert np.abs(new[cy, cx] - bg[cy, cx]).sum() > 0  # tâm vật vừa dán khác nền cũ


def test_deterministic_and_clean_regenerates(mini_ds, cfg):
    a = copy_paste_augment(mini_ds, cfg, n_new=8, seed=5)
    snap = {n: (mini_ds / "images" / "train" / n).read_bytes() for n in a.created}
    b = copy_paste_augment(mini_ds, cfg, n_new=8, seed=5)  # clean=True mặc định
    assert a.created == b.created and snap == {
        n: (mini_ds / "images" / "train" / n).read_bytes() for n in b.created
    }
    c = copy_paste_augment(mini_ds, cfg, n_new=8, seed=6)
    assert a.created != c.created or snap != {
        n: (mini_ds / "images" / "train" / n).read_bytes() for n in c.created if n in snap
    }
    # sau khi sinh lại, ảnh cũ không sót
    manifest = json.loads((mini_ds / MANIFEST).read_text(encoding="utf-8"))
    on_disk = {p.name for p in (mini_ds / "images" / "train").iterdir() if "_cp" in p.name}
    assert on_disk == set(manifest["created"])


def test_remove_generated_restores_original(mini_ds, cfg):
    orig = tree_hash(mini_ds, "images/train") + tree_hash(mini_ds, "labels/train")
    copy_paste_augment(mini_ds, cfg, n_new=6, seed=1)
    assert remove_generated(mini_ds) > 0
    assert tree_hash(mini_ds, "images/train") + tree_hash(mini_ds, "labels/train") == orig
    assert remove_generated(mini_ds) == 0


def test_clean_false_refuses_to_stack(mini_ds, cfg):
    copy_paste_augment(mini_ds, cfg, n_new=3, seed=1)
    with pytest.raises(ValueError, match="clean=True"):
        copy_paste_augment(mini_ds, cfg, n_new=3, seed=1, clean=False)


def test_needs_small_objects_in_train(mini_ds, cfg):
    with pytest.raises(ValueError, match="Không có vật nào"):
        copy_paste_augment(mini_ds, cfg, n_new=3, classes=("hand",))

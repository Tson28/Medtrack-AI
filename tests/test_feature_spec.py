import re
from pathlib import Path

import numpy as np
import pytest

import medtrack.features.spec as spec
from medtrack.features.missing import apply_hold_decay


def test_dimensions():
    assert spec.NUM_FEATURES == 27
    assert spec.NUM_MASKS == 4
    assert spec.NUM_INPUT_DIMS == 31
    assert 27 <= spec.NUM_FEATURES <= 32


def test_names_unique_and_groups_partition_features():
    assert len(set(spec.FEATURE_NAMES)) == spec.NUM_FEATURES
    covered = []
    for g in spec.GROUPS:
        sl = spec.GROUP_SLICES[g]
        covered += list(range(sl.start, sl.stop))
        assert all(spec.FEATURES[i].group == g for i in range(sl.start, sl.stop))
    assert covered == list(range(spec.NUM_FEATURES))


def test_feature_spec_md_is_up_to_date_and_lists_every_dimension():
    path = Path(spec.__file__).with_name("FEATURE_SPEC.md")
    text = path.read_text(encoding="utf-8")
    assert text == spec.render_markdown(), "Chạy `make feature-spec` để sinh lại tài liệu"
    names = re.findall(r"^\| (\d+) \| `([a-z_0-9]+)` \| (?:yolo|face|hand|pose) \|", text, re.M)
    assert [n for _, n in names] == list(spec.FEATURE_NAMES)
    assert [int(i) for i, _ in names] == list(range(spec.NUM_FEATURES))


def test_every_feature_documents_unit_compute_and_missing():
    for f in spec.FEATURES:
        assert f.unit and f.compute and f.missing


def test_mask_violation_counter():
    feats = np.zeros((3, spec.NUM_FEATURES))
    masks = np.ones((3, spec.NUM_MASKS))
    assert spec.count_mask_violations(feats, masks) == 0
    feats[1, spec.FEATURE_INDEX["mar"]] = 1.0
    masks[1, 1] = 0
    assert spec.count_mask_violations(feats, masks) == 1


def test_flip_sign_marks_horizontal_features_only():
    neg = {spec.FEATURE_NAMES[i] for i in np.flatnonzero(spec.FLIP_SIGN < 0)}
    assert {"pill_dx", "head_yaw", "pose_wrist_dx", "pose_head_tilt"} <= neg
    assert "mar" not in neg and "pill_dy" not in neg


def test_hold_decay_linear_then_zero_with_mask_off():
    values = np.ones((14, 2))
    visible = np.array([1, 1] + [0] * 12, dtype=bool)
    out, mask = apply_hold_decay(values, visible, hold_frames=10)
    assert list(mask[:2]) == [1, 1]
    assert out[2, 0] == pytest.approx(0.9) and mask[2] == 1
    assert out[10, 0] == pytest.approx(0.1) and mask[10] == 1
    assert mask[11] == 0 and not out[11:].any()  # mask = 0 thì đặc trưng = 0
    assert np.all(np.diff(out[1:11, 0]) < 0)  # suy giảm đơn điệu


def test_hold_decay_never_seen_and_fully_visible():
    out, mask = apply_hold_decay(np.ones((5, 1)), np.zeros(5, dtype=bool), 10)
    assert not out.any() and not mask.any()
    out, mask = apply_hold_decay(np.full((5, 1), 2.0), np.ones(5, dtype=bool), 10)
    assert (out == 2.0).all() and mask.all()

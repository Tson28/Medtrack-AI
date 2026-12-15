import csv
import json
from pathlib import Path

import numpy as np
import pytest

from medtrack.config import AppConfig
from medtrack.data.validate import validate_dataset
from medtrack.features.spec import FEATURE_INDEX


def _rows(path: Path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def _write_rows(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)


def _has(msgs, text):
    return any(text in m for m in msgs)


def test_clean_synthetic_dataset_has_no_errors(synthetic_root, cfg):
    rep = validate_dataset(synthetic_root, cfg)
    assert rep.ok, rep.format()
    assert rep.stats["n_sessions"] == 80 and rep.stats["n_subjects"] == 10
    assert sum(rep.stats["split_sizes"].values()) == 10
    assert set(rep.stats["class_seconds"]) >= {"idle", "swallow", "cough", "spit_out"}


def test_missing_clip_file(mutable_root, cfg):
    (mutable_root / "clips" / "subj_000_S1_00.npz").unlink()
    rep = validate_dataset(mutable_root, cfg)
    assert not rep.ok and _has(rep.errors, "Thiếu tệp clip cho subj_000_S1_00")


def test_missing_metadata_files(mutable_root, cfg):
    (mutable_root / cfg.data.annotations_file).unlink()
    (mutable_root / cfg.data.sessions_file).unlink()
    rep = validate_dataset(mutable_root, cfg)
    assert _has(rep.errors, "Thiếu annotations.csv") and _has(rep.errors, "Thiếu sessions.json")


def test_overlapping_segments(mutable_root, cfg):
    p = mutable_root / cfg.data.annotations_file
    rows = _rows(p)
    i = next(k for k, r in enumerate(rows) if r[0] == "subj_001_S1_00" and float(r[2]) > 1)
    rows[i][2] = f"{float(rows[i][2]) - 0.5:.6f}"
    _write_rows(p, rows)
    rep = validate_dataset(mutable_root, cfg)
    assert _has(rep.errors, "chồng lấn")


def test_label_out_of_vocabulary_and_bad_times(mutable_root, cfg):
    p = mutable_root / cfg.data.annotations_file
    rows = _rows(p)
    rows[1][4] = "dance"
    rows[2][2], rows[2][3] = "5", "1"
    _write_rows(p, rows)
    rep = validate_dataset(mutable_root, cfg)
    assert _has(rep.errors, "dòng 2") and _has(rep.errors, "dòng 3")


def test_segment_beyond_clip_duration(mutable_root, cfg):
    p = mutable_root / cfg.data.annotations_file
    rows = _rows(p)
    last = max(k for k, r in enumerate(rows) if r[0] == "subj_002_S2_00")
    rows[last][3] = "999"
    _write_rows(p, rows)
    assert _has(validate_dataset(mutable_root, cfg).errors, "vượt độ dài clip")


def test_gap_is_only_a_warning(mutable_root, cfg):
    p = mutable_root / cfg.data.annotations_file
    rows = _rows(p)
    k = next(i for i, r in enumerate(rows) if r[0] == "subj_003_S1_00" and r[4] == "pill_to_mouth")
    del rows[k]
    _write_rows(p, rows)
    rep = validate_dataset(mutable_root, cfg)
    assert _has(rep.warnings, "khoảng trống")
    assert not _has(rep.errors, "chồng lấn")


def _edit_sessions(root: Path, cfg: AppConfig, fn):
    p = root / cfg.data.sessions_file
    data = json.loads(p.read_text(encoding="utf-8"))
    fn(data)
    p.write_text(json.dumps(data), encoding="utf-8")


def test_session_level_errors(mutable_root, cfg):
    def mutate(d):
        d[0]["outcome"] = "NEEDS_REVIEW"
        d[1]["lighting"] = "disco"
        d[2]["session_id"] = d[3]["session_id"]
        d[4]["subject_id"] = "someone_else"
        d[5]["difficulty_flags"] = ["not_a_flag"]

    _edit_sessions(mutable_root, cfg, mutate)
    errs = validate_dataset(mutable_root, cfg).errors
    assert _has(errs, "không phải nhãn thật")
    assert _has(errs, "lighting 'disco'")
    assert _has(errs, "bị trùng")
    assert _has(errs, "khác với annotations")
    assert _has(errs, "sessions.json[5]")


def test_annotated_clip_without_session_is_error(mutable_root, cfg):
    _edit_sessions(mutable_root, cfg, lambda d: d.pop(10))
    assert _has(validate_dataset(mutable_root, cfg).errors, "không có phiên")


def test_num_sips_mismatch_is_warning(mutable_root, cfg):
    def mutate(d):
        d[0]["num_sips"] += 2

    _edit_sessions(mutable_root, cfg, mutate)
    assert _has(validate_dataset(mutable_root, cfg).warnings, "num_sips")


def test_leak_in_splits_is_error(mutable_root, cfg):
    p = mutable_root / cfg.data.splits_file
    data = json.loads(p.read_text(encoding="utf-8"))
    data["test"].append(data["train"][0])
    p.write_text(json.dumps(data), encoding="utf-8")
    rep = validate_dataset(mutable_root, cfg)
    assert not rep.ok and _has(rep.errors, "Rò rỉ")


def test_unknown_subject_in_splits_is_error(mutable_root, cfg):
    p = mutable_root / cfg.data.splits_file
    data = json.loads(p.read_text(encoding="utf-8"))
    data["val"].append("ghost")
    p.write_text(json.dumps(data), encoding="utf-8")
    assert _has(validate_dataset(mutable_root, cfg).errors, "không có trong dữ liệu")


def test_mask_invariant_violation_in_clip(mutable_root, cfg):
    path = mutable_root / "clips" / "subj_000_S2_00.npz"
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["masks"][5, 1] = 0
    arrs["features"][5, FEATURE_INDEX["mar"]] = 0.7
    np.savez(path, **arrs)
    assert _has(validate_dataset(mutable_root, cfg).errors, "mask = 0 nhưng đặc trưng khác 0")


def test_class_imbalance_warning_is_configurable(synthetic_root, cfg):
    strict = cfg.model_copy(deep=True)
    strict.data.validation.min_class_share = 0.2
    rep = validate_dataset(synthetic_root, strict)
    assert rep.ok and _has(rep.warnings, "mất cân bằng")
    assert rep.stats["class_imbalance_ratio"] > 10


def test_missing_class_warning(mutable_root, cfg):
    p = mutable_root / cfg.data.annotations_file
    rows = [r for r in _rows(p) if r[4] != "cough"]
    _write_rows(p, rows)
    assert _has(validate_dataset(mutable_root, cfg).warnings, "'cough' không có đoạn nào")


@pytest.mark.parametrize("field", ["start_sec", "end_sec"])
def test_negative_or_nan_numbers_are_reported_not_crashing(mutable_root, cfg, field):
    p = mutable_root / cfg.data.annotations_file
    rows = _rows(p)
    rows[1][2 if field == "start_sec" else 3] = "abc"
    _write_rows(p, rows)
    assert not validate_dataset(mutable_root, cfg).ok

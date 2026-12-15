from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from medtrack.data.annotations import (
    ClipArrays,
    Segment,
    SessionRecord,
    frame_labels_to_segments,
    group_by_clip,
    load_clip_npz,
    read_segments_csv,
    read_segments_lenient,
    read_sessions_json,
    save_clip_npz,
    segments_to_frame_labels,
    write_segments_csv,
    write_sessions_json,
)
from medtrack.features.spec import FEATURE_NAMES, NUM_FEATURES, NUM_MASKS
from medtrack.schemas import Action


def seg(start, end, label="idle", clip="c1", subj="s1"):
    return Segment(clip_id=clip, subject_id=subj, start_sec=start, end_sec=end, label=label)


def test_segment_validation():
    with pytest.raises(ValidationError):
        seg(2, 1)
    with pytest.raises(ValidationError):
        seg(-1, 1)
    with pytest.raises(ValidationError):
        seg(0, 1, label="dance")


def test_csv_roundtrip_and_grouping(tmp_path: Path):
    segs = [seg(1, 2, "swallow"), seg(0, 1, "idle"), seg(0, 3, "idle", clip="c2")]
    p = tmp_path / "a.csv"
    write_segments_csv(p, segs)
    back = read_segments_csv(p)
    assert back == segs
    groups = group_by_clip(back)
    assert [s.start_sec for s in groups["c1"]] == [0, 1]


def test_lenient_reader_reports_line_numbers(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "clip_id,subject_id,start_sec,end_sec,label\n"
        "c,s,0,1,idle\nc,s,2,1,idle\nc,s,0,1,dance\nc,s,-1,1,idle\n",
        encoding="utf-8",
    )
    segs, errs = read_segments_lenient(p)
    assert len(segs) == 1 and len(errs) == 3
    assert errs[0].startswith("dòng 3") and errs[1].startswith("dòng 4")
    with pytest.raises(ValueError):
        read_segments_csv(p)


def test_wrong_header(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text("clip,subject\n", encoding="utf-8")
    _, errs = read_segments_lenient(p)
    assert errs and "Cột sai" in errs[0]


def test_frame_label_roundtrip():
    rng = np.random.default_rng(0)
    labels = np.repeat(rng.integers(0, 8, size=30), rng.integers(1, 15, size=30)).astype(np.int8)
    segs = frame_labels_to_segments(labels, 20.0, "c", "s")
    assert all(a.end_sec == b.start_sec for a, b in zip(segs, segs[1:], strict=False))
    back = segments_to_frame_labels(segs, len(labels), 20.0)
    assert np.array_equal(back, labels)


def test_gaps_are_filled_with_idle():
    labels = segments_to_frame_labels([seg(1, 2, "swallow")], 60, 20.0)
    assert (labels[:20] == 7).all() and (labels[20:40] == 3).all() and (labels[40:] == 7).all()


def _record(**over):
    kw = dict(session_id="c1", subject_id="s1", outcome="TAKEN", num_sips=1,
              verified_by_mouth_check=True, pill_type="capsule", lighting="normal",
              camera_angle="frontal")  # fmt: skip
    kw.update(over)
    return SessionRecord(**kw)


def test_sessions_roundtrip_and_validation(tmp_path: Path):
    recs = [_record(), _record(session_id="c2", difficulty_flags=["cough"], time_to_complete_sec=5)]
    p = tmp_path / "s.json"
    write_sessions_json(p, recs)
    assert read_sessions_json(p) == recs
    with pytest.raises(ValidationError):
        _record(difficulty_flags=["cough", "cough"])
    with pytest.raises(ValidationError):
        _record(num_sips=-1)
    with pytest.raises(ValidationError):
        _record(unknown_field=1)


def test_clip_npz_roundtrip_and_shape_errors(tmp_path: Path):
    n = 12
    clip = ClipArrays(
        np.zeros((n, NUM_FEATURES), np.float32), np.ones((n, NUM_MASKS), np.uint8),
        np.full(n, 7, np.int8), 20.0,
    )  # fmt: skip
    p = tmp_path / "c.npz"
    save_clip_npz(p, clip, FEATURE_NAMES)
    back = load_clip_npz(p)
    assert back.n_frames == n and back.duration_sec == pytest.approx(0.6)
    np.savez(tmp_path / "bad.npz", features=np.zeros((n, 5)), masks=np.ones((n, 4)),
             labels=np.zeros(n), fps=20.0)  # fmt: skip
    with pytest.raises(ValueError):
        load_clip_npz(tmp_path / "bad.npz")
    np.savez(tmp_path / "miss.npz", features=np.zeros((n, NUM_FEATURES)))
    with pytest.raises(ValueError):
        load_clip_npz(tmp_path / "miss.npz")


def test_action_order_matches_class_index():
    assert [a.value for a in Action][-1] == "idle" and len(Action) == 8

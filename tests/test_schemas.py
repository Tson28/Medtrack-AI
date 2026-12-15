from datetime import datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_INPUT_DIMS, NUM_MASKS
from medtrack.schemas import (
    Detection,
    DifficultyFlag,
    FrameFeatures,
    Outcome,
    SessionEvent,
    VLMResult,
    WindowBatch,
)


def test_detection_valid_and_center():
    d = Detection(cls="pill", conf=0.9, xyxy=(0, 0, 10, 20))
    assert d.center == (5.0, 10.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cls": "pill", "conf": 1.2, "xyxy": (0, 0, 1, 1)},
        {"cls": "pill", "conf": 0.5, "xyxy": (5, 0, 1, 1)},
        {"cls": "banana", "conf": 0.5, "xyxy": (0, 0, 1, 1)},
        {"cls": "pill", "conf": 0.5, "xyxy": (0, 0, float("nan"), 1)},
    ],
)
def test_detection_invalid(kwargs):
    with pytest.raises(ValidationError):
        Detection(**kwargs)


def _frame(values=None, mask=(1, 1, 1, 1)):
    return FrameFeatures(
        frame_idx=0,
        timestamp_sec=0.0,
        values=values if values is not None else [0.1] * NUM_FEATURES,
        mask=list(mask),
    )


def test_frame_features_vector_shape():
    assert _frame().to_vector().shape == (NUM_INPUT_DIMS,)


def test_frame_features_rejects_nonzero_under_zero_mask():
    vals = [0.0] * NUM_FEATURES
    vals[FEATURE_INDEX["mar"]] = 0.5
    with pytest.raises(ValidationError):
        _frame(vals, mask=(1, 0, 1, 1))
    _frame(vals, mask=(1, 1, 1, 1))  # hợp lệ khi face_ok = 1


def test_frame_features_rejects_bad_inputs():
    with pytest.raises(ValidationError):
        _frame([0.0] * (NUM_FEATURES - 1))
    with pytest.raises(ValidationError):
        _frame([float("nan")] * NUM_FEATURES)
    with pytest.raises(ValidationError):
        _frame(mask=(1, 1, 2, 1))


def _batch_x(b=2, t=50):
    x = np.zeros((b, t, NUM_INPUT_DIMS), dtype=np.float32)
    x[..., NUM_FEATURES:] = 1.0
    x[..., :NUM_FEATURES] = 0.3
    return x


def _window(**over):
    kw = dict(x=_batch_x(), y=np.array([0, 7]), clip_ids=["a", "b"], subject_ids=["s", "s"],
              start_frames=[0, 10])  # fmt: skip
    kw.update(over)
    return WindowBatch(**kw)


def test_window_batch_valid():
    w = _window()
    assert len(w) == 2
    assert w.features.shape == (2, 50, NUM_FEATURES)
    assert w.masks.shape == (2, 50, NUM_MASKS)


def test_window_batch_rejects_violations():
    x = _batch_x()
    x[0, 0, FEATURE_INDEX["mar"]] = 0.5
    x[0, 0, NUM_FEATURES + 1] = 0.0  # face_ok = 0 nhưng mar != 0
    with pytest.raises(ValidationError):
        _window(x=x)
    bad = _batch_x()
    bad[0, 0, NUM_FEATURES] = 0.5
    with pytest.raises(ValidationError):
        _window(x=bad)
    with pytest.raises(ValidationError):
        _window(x=np.zeros((2, 50, 10)))
    with pytest.raises(ValidationError):
        _window(y=np.array([0, 8]))
    with pytest.raises(ValidationError):
        _window(clip_ids=["a"])
    with pytest.raises(ValidationError):
        _window(x=np.full((2, 50, NUM_INPUT_DIMS), np.nan))


def _event(outcome=Outcome.TAKEN, probs=None, **over):
    t0 = datetime(2026, 11, 25, 8, 0, 0)
    kw = dict(
        session_id="s1",
        timestamp_start=t0,
        timestamp_end=t0 + timedelta(seconds=30),
        outcome=outcome,
        probabilities=probs or {outcome: 0.8, Outcome.MISSED: 0.2}
        if outcome != Outcome.MISSED
        else {Outcome.MISSED: 1.0},
        num_sips=1,
        needs_review=outcome == Outcome.NEEDS_REVIEW,
    )
    kw.update(over)
    return SessionEvent(**kw)


@pytest.mark.parametrize("outcome", list(Outcome))
def test_event_description_always_hedged(outcome):
    ev = _event(outcome)
    text = ev.describe()
    assert "ước lượng" in text
    assert "chắc chắn" not in text


def test_event_json_roundtrip_and_flags_in_description():
    ev = _event(difficulty_flags=[DifficultyFlag.COUGH])
    again = SessionEvent.model_validate_json(ev.model_dump_json())
    assert again == ev
    assert "cough" in ev.describe()


def test_event_rejects_inconsistencies():
    with pytest.raises(ValidationError):
        _event(probs={Outcome.TAKEN: 0.5, Outcome.MISSED: 0.2})
    with pytest.raises(ValidationError):
        _event(Outcome.NEEDS_REVIEW, needs_review=False)
    with pytest.raises(ValidationError):
        _event(needs_review=True)
    with pytest.raises(ValidationError):
        _event(timestamp_end=datetime(2020, 1, 1))
    with pytest.raises(ValidationError):
        _event(difficulty_flags=[DifficultyFlag.COUGH, DifficultyFlag.COUGH])


def test_vlm_result_schema():
    ok = VLMResult(pill_taken=True, water_drunk=True, confidence=0.7, reason="thấy uống nước")
    assert ok.difficulty_signs == []
    for bad in (
        dict(confidence=1.5),
        dict(reason="x" * 201),
        dict(difficulty_signs=["dancing"]),
        dict(extra_field=1),
    ):
        kw = dict(pill_taken=True, water_drunk=False, confidence=0.5, reason="ok")
        kw.update(bad)
        with pytest.raises(ValidationError):
            VLMResult(**kw)

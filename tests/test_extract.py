import json
import logging
from pathlib import Path

import numpy as np
import pytest

from helpers import make_video

pytest.importorskip("cv2")
from typer.testing import CliRunner  # noqa: E402

from medtrack.cli import app  # noqa: E402
from medtrack.data.annotations import load_clip_npz  # noqa: E402
from medtrack.features.spec import FEATURE_NAMES, count_mask_violations  # noqa: E402
from medtrack.io.video import (  # noqa: E402
    VideoError,
    iter_sampled_frames,
    native_indices_for_sampling,
    probe_video,
)
from medtrack.train.extract_keypoints import build_backends, extract_clip, run_extract  # noqa: E402

runner = CliRunner()


@pytest.fixture(scope="module")
def video30(tmp_path_factory) -> Path:
    return make_video(tmp_path_factory.mktemp("vid") / "v30.mp4", n_frames=90, fps=30.0)


# ----------------------------------------------------------------------------- lấy mẫu video


def test_sampling_indices_pure_function():
    assert native_indices_for_sampling(30, 20, 5) == [0, 2, 3, 5, 6]  # round(k * 1,5)
    assert native_indices_for_sampling(60, 20, 4) == [0, 3, 6, 9]
    assert native_indices_for_sampling(10, 20, 4) == [
        0,
        1,
        2,
        3,
    ]  # chậm hơn mục tiêu: dùng mọi khung


def test_iter_sampled_frames_resamples_by_time(video30):
    frames = list(iter_sampled_frames(video30, 20.0))
    assert len(frames) == 60  # 3 s x 20 FPS
    assert [f.native_index for f in frames[:5]] == [0, 2, 3, 5, 6]
    assert [f.index for f in frames] == list(range(60))
    ts = [f.timestamp_sec for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert frames[0].frame_bgr.shape == (240, 320, 3)
    assert frames[3].timestamp_sec == pytest.approx(5 / 30)


def test_max_frames_limits_samples(video30):
    assert len(list(iter_sampled_frames(video30, 20.0, max_frames=7))) == 7


def test_video_slower_than_target_uses_every_frame_and_warns(tmp_path, caplog):
    path = make_video(tmp_path / "slow.mp4", n_frames=20, fps=10.0)
    with caplog.at_level(logging.WARNING):
        frames = list(iter_sampled_frames(path, 20.0))
        info = probe_video(path, 20.0, 30.0)
    assert len(frames) == 20 and info.effective_fps == pytest.approx(10.0)
    assert "thấp hơn mục tiêu" in caplog.text


def test_missing_or_corrupt_video_raises(tmp_path):
    with pytest.raises(VideoError):
        probe_video(tmp_path / "nope.mp4", 20.0, 30.0)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        probe_video(bad, 20.0, 30.0)


# ----------------------------------------------------------------------------- trích xuất


def test_extract_clip_with_mock_backends(video30, cfg):
    det, mp = build_backends(cfg, "mock", "mock")
    res = extract_clip(video30, det, mp, cfg)
    assert res.n_frames == 60 and res.fps == 20.0 and res.is_mock
    assert res.features.shape == (60, len(FEATURE_NAMES)) and res.masks.shape == (60, 4)
    assert count_mask_violations(res.features, res.masks) == 0
    assert np.isfinite(res.features).all()
    assert res.avg_fps > 0 and res.wall_sec > 0
    names = [s.name for s in res.stage_stats]
    assert {"read", "yolo", "mediapipe", "features", "total"} <= set(names)
    for s in res.stage_stats:
        assert s.count > 0 and 0 <= s.p50_ms <= s.max_ms and s.mean_ms >= 0
    assert set(res.mask_rate) == {"yolo", "face", "hand", "pose"}


def test_warmup_frames_are_excluded_from_latency_stats(video30, cfg):
    det, mp = build_backends(cfg, "mock", "mock")
    res = extract_clip(video30, det, mp, cfg, max_frames=10)
    yolo = next(s for s in res.stage_stats if s.name == "yolo")
    assert yolo.count == 10 - cfg.runtime.latency_warmup_frames


def test_disabled_backends_give_zero_masks(video30, cfg):
    det, mp = build_backends(cfg, "none", "none")
    res = extract_clip(video30, det, mp, cfg, max_frames=12)
    assert not res.masks.any() and not res.features.any() and not res.is_mock
    assert res.backends == {"yolo": "none", "mediapipe": "none"}


def test_invalid_backend_names(cfg):
    with pytest.raises(ValueError):
        build_backends(cfg, "bogus", "real")
    with pytest.raises(ValueError):
        build_backends(cfg, "none", "bogus")


def test_run_extract_writes_clip_meta_and_run_info_without_any_frames(video30, cfg, tmp_path):
    out = tmp_path / "out"
    res, npz = run_extract(video30, out, cfg, detector="mock", mediapipe="mock")
    clip = load_clip_npz(npz)
    assert clip.labels is None and clip.n_frames == res.n_frames and clip.fps == 20.0
    with np.load(npz) as z:
        assert str(z["source"]) == "mock"
        assert len(z["timestamps"]) == len(z["native_indices"]) == clip.n_frames
        assert [str(n) for n in z["feature_names"]] == list(FEATURE_NAMES)
    meta = json.loads((out / "v30.meta.json").read_text(encoding="utf-8"))
    assert meta["mock"] is True and meta["avg_fps"] > 0 and "yolo" in meta["latency_ms"]
    info = json.loads((out / "run" / "run_info.json").read_text(encoding="utf-8"))
    assert "hash" in info["git"] and info["seed"] == cfg.project.seed
    produced = {p.suffix for p in out.rglob("*") if p.is_file()}
    assert produced <= {".npz", ".json", ".yaml"}, "không được ghi ảnh/video thô"


# ----------------------------------------------------------------------------- CLI


def test_cli_extract_prints_fps_and_per_block_latency(video30, tmp_path):
    res = runner.invoke(
        app, ["extract", "--video", str(video30), "--out", str(tmp_path / "o"), "--mock"]
    )
    assert res.exit_code == 0, res.output
    out = res.output
    assert "FPS trung bình:" in out and "GIẢ LẬP" in out
    for block in ("read", "yolo", "mediapipe", "features", "total"):
        assert block in out
    assert (tmp_path / "o" / "v30.npz").is_file()
    fps = float(out.split("FPS trung bình:")[1].split()[0])
    assert fps > 0


def test_cli_extract_real_backend_without_models_fails_with_clear_message(video30, tmp_path):
    res = runner.invoke(
        app,
        ["extract", "--video", str(video30), "--out", str(tmp_path / "o"),
         "--detector", "none", "--mediapipe", "real"],
    )  # fmt: skip
    assert res.exit_code == 2
    assert "Thiếu mô hình MediaPipe" in res.output and "--mock" in res.output
    assert not (tmp_path / "o" / "v30.npz").exists()


def test_cli_extract_missing_video_and_bad_args(tmp_path):
    r = runner.invoke(app, ["extract", "--video", str(tmp_path / "x.mp4"), "--out", str(tmp_path)])
    assert r.exit_code == 2 and "Không tìm thấy video" in r.output
    v = make_video(tmp_path / "ok.mp4", n_frames=10)
    r = runner.invoke(app, ["extract", "--video", str(v), "--out", str(tmp_path / "o"),
                            "--detector", "bogus", "--mediapipe", "none"])  # fmt: skip
    assert r.exit_code == 2


def test_cli_extract_max_frames(video30, tmp_path):
    r = runner.invoke(
        app, ["extract", "--video", str(video30), "--out", str(tmp_path / "o"), "--mock",
              "--max-frames", "15"],
    )  # fmt: skip
    assert r.exit_code == 0 and "Đã xử lý 15 khung" in r.output

"""TCN: nhân quả, chuẩn hóa, augmentation giữ bất biến mask, loss, checkpoint, huấn luyện thử."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from medtrack.config import AppConfig, TCNAugmentConfig  # noqa: E402
from medtrack.data.dataset import load_split_clips  # noqa: E402
from medtrack.features.spec import (  # noqa: E402
    FEATURE_INDEX,
    MOUTH_REF_IDX,
    NUM_FEATURES,
    NUM_INPUT_DIMS,
    count_mask_violations,
)
from medtrack.models import tcn as tcn_mod  # noqa: E402
from medtrack.models.tcn import (  # noqa: E402
    TCN,
    FeatureNormalizer,
    FocalLoss,
    augment_window,
    class_weights,
    load_checkpoint,
    observed_mask,
    predict_proba,
    receptive_field,
    save_checkpoint,
    window_probs_to_frames,
)
from medtrack.train import train_tcn as tt  # noqa: E402
from medtrack.train.train_tcn import SYNTHETIC_WARNING, build_windows, train_tcn  # noqa: E402

FACE = NUM_FEATURES + 1


@pytest.fixture(scope="module")
def windows(cfg: AppConfig, synthetic_root):
    clips = load_split_clips(synthetic_root, cfg)
    return build_windows(clips["train"], cfg, drop_noisy=True)


def small_cfg(cfg: AppConfig) -> AppConfig:
    c = cfg.model_copy(deep=True)
    c.tcn = c.tcn.model_copy(update={"channels": 16, "norm_groups": 4, "batch_size": 128})
    return c


# --------------------------------------------------------------------------- kiến trúc


def test_receptive_field_covers_window(cfg: AppConfig) -> None:
    rf = receptive_field(cfg.tcn.kernel_size, cfg.tcn.dilations)
    assert rf == 61 and rf >= cfg.windowing.size_frames
    assert TCN(cfg.tcn).receptive_field == rf


def test_output_shapes(cfg: AppConfig) -> None:
    m = TCN(cfg.tcn).eval()
    x = torch.randn(3, 50, NUM_INPUT_DIMS)
    assert m(x).shape == (3, 8)
    assert m.forward_sequence(x).shape == (3, 50, 8)
    with pytest.raises(ValueError):
        m(torch.randn(3, 50, 5))


def test_causal_future_does_not_change_past(cfg: AppConfig) -> None:
    torch.manual_seed(0)
    m = TCN(cfg.tcn).eval()
    x = torch.randn(1, 50, NUM_INPUT_DIMS)
    y = x.clone()
    y[:, 30:] = torch.randn(1, 20, NUM_INPUT_DIMS) * 5
    a, b = m.forward_sequence(x), m.forward_sequence(y)
    assert torch.allclose(a[:, :30], b[:, :30], atol=1e-6)
    assert not torch.allclose(a[:, 30:], b[:, 30:])


def test_receptive_field_is_exact(cfg: AppConfig) -> None:
    """Khung cách bước cuối >= vùng tiếp nhận không ảnh hưởng đầu ra bước cuối."""
    torch.manual_seed(0)
    m = TCN(cfg.tcn).eval()
    rf = m.receptive_field
    x = torch.randn(1, rf + 10, NUM_INPUT_DIMS)
    y = x.clone()
    y[:, :10] = 99.0  # chỉ đổi các khung ngoài vùng tiếp nhận
    assert torch.allclose(m(x), m(y), atol=1e-5)
    z = x.clone()
    z[:, 10] = 99.0  # khung đầu tiên trong vùng tiếp nhận
    assert not torch.allclose(m(x), m(z), atol=1e-5)


# --------------------------------------------------------------------------- chuẩn hóa


def test_normalizer_zeroes_unobserved(windows) -> None:
    norm = FeatureNormalizer.fit(windows.x)
    xn = norm.transform(windows.x)
    obs = observed_mask(windows.x)
    assert np.all(xn[..., :NUM_FEATURES][~obs] == 0)
    assert np.array_equal(xn[..., NUM_FEATURES:], windows.x[..., NUM_FEATURES:])
    assert count_mask_violations(xn[..., :NUM_FEATURES], xn[..., NUM_FEATURES:]) == 0


def test_normalizer_mouth_ref_needs_face() -> None:
    x = np.zeros((1, 2, NUM_INPUT_DIMS), np.float32)
    x[..., NUM_FEATURES:] = 1.0
    x[0, 1, FACE] = 0.0  # khung 2 mất mặt
    obs = observed_mask(x)
    assert obs[0, 0, MOUTH_REF_IDX].all() and not obs[0, 1, MOUTH_REF_IDX].any()
    assert obs[0, 1, FEATURE_INDEX["hand_openness"]]  # không cần tham chiếu mặt


def test_normalizer_stats_ignore_unobserved() -> None:
    rng = np.random.default_rng(0)
    x = np.zeros((10, 20, NUM_INPUT_DIMS), np.float32)
    x[..., NUM_FEATURES:] = 1.0
    j = FEATURE_INDEX["mar"]
    x[..., j] = rng.normal(0.5, 0.1, size=(10, 20))
    x[:5, :, FACE] = 0.0
    x[:5, :, j] = 0.0  # khung mất mặt: giá trị 0 không được kéo trung bình xuống
    norm = FeatureNormalizer.fit(x)
    assert norm.mean[j] == pytest.approx(x[5:, :, j].mean(), abs=1e-6)
    rt = FeatureNormalizer.from_dict(json.loads(json.dumps(norm.to_dict())))
    assert np.allclose(rt.transform(x), norm.transform(x))


# --------------------------------------------------------------------------- augmentation


def test_augment_preserves_mask_invariant(windows) -> None:
    rng = np.random.default_rng(0)
    aug = TCNAugmentConfig(time_warp_max=0.2, group_dropout_prob=0.5, flip_prob=0.5)
    for i in range(0, len(windows.x), 7):
        w = augment_window(windows.x[i], aug, rng)
        assert w.shape == windows.x[i].shape
        assert count_mask_violations(w[:, :NUM_FEATURES], w[:, NUM_FEATURES:]) == 0
        face_off = w[:, FACE] == 0
        assert np.all(w[face_off][:, MOUTH_REF_IDX] == 0)


def test_augment_noop_and_flip(windows) -> None:
    rng = np.random.default_rng(0)
    w = windows.x[0]
    none = TCNAugmentConfig(time_warp_max=0.0, group_dropout_prob=0.0, flip_prob=0.0, noise_std=0)
    assert np.array_equal(augment_window(w, none, rng), w)
    flip = none.model_copy(update={"flip_prob": 1.0})
    twice = augment_window(augment_window(w, flip, rng), flip, rng)
    assert np.array_equal(twice, w)
    dx = FEATURE_INDEX["pill_dx"]
    assert np.allclose(augment_window(w, flip, rng)[:, dx], -w[:, dx])


def test_time_warp_keeps_last_frame(windows) -> None:
    rng = np.random.default_rng(1)
    aug = TCNAugmentConfig(time_warp_max=0.3, group_dropout_prob=0.0, flip_prob=0.0)
    w = windows.x[3]
    for _ in range(10):
        assert np.array_equal(augment_window(w, aug, rng)[-1], w[-1])


# --------------------------------------------------------------------------- loss


def test_class_weights() -> None:
    y = np.array([0, 0, 0, 1])
    w = class_weights(y, 3, "inverse_freq")
    assert w[0] == pytest.approx(4 / (2 * 3)) and w[1] == pytest.approx(4 / 2) and w[2] == 0
    assert np.all(class_weights(y, 3, "none") == 1)


def test_focal_gamma0_equals_weighted_ce() -> None:
    torch.manual_seed(0)
    logits = torch.randn(16, 8)
    target = torch.randint(0, 8, (16,))
    w = torch.rand(8) + 0.1
    ce = torch.nn.functional.cross_entropy(logits, target, weight=w)
    assert torch.allclose(FocalLoss(0.0, w)(logits, target), ce, atol=1e-6)
    assert FocalLoss(2.0, w)(logits, target) < ce


# --------------------------------------------------------------------------- suy luận, checkpoint


def test_window_probs_to_frames() -> None:
    probs = np.eye(3)[[0, 1, 2]]
    starts = np.array([0, 10, 20])
    f = window_probs_to_frames(probs, starts, n_frames=75, size=50, stride=10)
    assert f.shape == (75, 3)
    assert np.all(f[:50].argmax(1) == 0)  # trước + chính cửa sổ đầu
    assert np.all(f[50:60].argmax(1) == 1) and np.all(f[60:].argmax(1) == 2)
    assert window_probs_to_frames(np.zeros((0, 3)), np.zeros(0), 10, 50, 10).sum() == 0


def test_checkpoint_roundtrip(tmp_path, cfg: AppConfig, windows) -> None:
    torch.manual_seed(0)
    m = TCN(cfg.tcn)
    norm = FeatureNormalizer.fit(windows.x)
    p = tmp_path / "m.pt"
    save_checkpoint(str(p), m, cfg.tcn, {"normalizer": norm.to_dict(), "synthetic_data": True})
    m2, n2, meta = load_checkpoint(str(p))
    x = windows.x[:20]
    assert np.allclose(predict_proba(m, norm, x), predict_proba(m2, n2, x), atol=1e-6)
    assert meta["synthetic_data"] is True


# --------------------------------------------------------------------------- huấn luyện


def test_train_tcn_smoke(tmp_path, cfg: AppConfig, synthetic_root) -> None:
    res = train_tcn(
        synthetic_root, tmp_path / "run", small_cfg(cfg), max_epochs=2, log=lambda s: None
    )
    for name in ("best.pt", "history.csv", "metrics.json", "report.md", "run_info.json",
                 "config_resolved.yaml"):  # fmt: skip
        assert (res.out_dir / name).is_file(), name
    assert res.synthetic and 1 <= res.best_epoch <= 2 and res.epochs_run == 2
    metrics = json.loads((res.out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["synthetic_data"] is True and metrics["warning"] == SYNTHETIC_WARNING
    assert set(metrics["splits"]) == {"val", "train"}  # test chỉ khi --final-test
    assert 0.0 <= metrics["splits"]["val"]["macro_f1"] <= 1.0
    assert SYNTHETIC_WARNING in (res.out_dir / "report.md").read_text(encoding="utf-8")
    model, norm, meta = load_checkpoint(str(res.checkpoint))
    assert meta["best_epoch"] == res.best_epoch and meta["synthetic_data"] is True
    assert meta["window"]["size_frames"] == cfg.windowing.size_frames


def test_train_tcn_final_test_adds_test_sets(tmp_path, cfg: AppConfig, synthetic_root) -> None:
    res = train_tcn(
        synthetic_root, tmp_path / "r", small_cfg(cfg), max_epochs=1, final_test=True,
        log=lambda s: None,
    )  # fmt: skip
    assert {"val", "test", "hard_test", "train"} <= set(res.metrics)


def test_early_stopping(tmp_path, cfg: AppConfig, synthetic_root, monkeypatch) -> None:
    """macro-F1 val không đổi -> dừng sau epoch 1 + patience; giữ epoch tốt nhất là 1."""

    def flat_eval(model, norm, ws):
        return {"macro_f1": 0.5, "accuracy": 0.5, "n": len(ws), "per_class": [], "confusion": [],
                "labels": [], "n_noisy_dropped": 0}  # fmt: skip

    monkeypatch.setattr(tt, "_evaluate", flat_eval)
    monkeypatch.setattr(tt, "render_report", lambda res, final: "")
    logs: list[str] = []
    res = train_tcn(
        synthetic_root, tmp_path / "r", small_cfg(cfg), max_epochs=50, patience=3, log=logs.append
    )
    assert res.stopped_early and res.epochs_run == 4 and res.best_epoch == 1
    assert any("Dừng sớm" in s for s in logs)


def test_train_tcn_is_reproducible(tmp_path, cfg: AppConfig, synthetic_root) -> None:
    c = small_cfg(cfg)
    a = train_tcn(synthetic_root, tmp_path / "a", c, max_epochs=1, log=lambda s: None)
    b = train_tcn(synthetic_root, tmp_path / "b", c, max_epochs=1, log=lambda s: None)
    assert a.metrics["val"]["confusion"] == b.metrics["val"]["confusion"]


def test_train_tcn_requires_val(tmp_path, cfg: AppConfig, mutable_root) -> None:
    from medtrack.data.splits import read_splits, write_splits

    sp = read_splits(mutable_root / cfg.data.splits_file)
    sp.train += sp.val
    sp.val = []
    sp.folds = []
    write_splits(mutable_root / cfg.data.splits_file, sp)
    with pytest.raises(ValueError, match="val"):
        train_tcn(mutable_root, tmp_path / "r", small_cfg(cfg), max_epochs=1, log=lambda s: None)


def test_module_exports_torch_free_helpers() -> None:
    assert callable(tcn_mod.window_probs_to_frames)

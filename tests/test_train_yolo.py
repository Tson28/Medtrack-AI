import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from medtrack.config import AppConfig
from medtrack.eval.detection import NoisyOracleDetector
from medtrack.train.train_yolo import (
    TrainingAbortError,
    _default_model_factory,
    apply_overrides,
    build_train_args,
    check_dataset_for_training,
    extract_ultralytics_metrics,
    resolve_weights,
    train_yolo,
)

pytest.importorskip("cv2")


@pytest.fixture()
def tcfg(cfg: AppConfig, tmp_path: Path) -> AppConfig:
    c = cfg.model_copy(deep=True)
    c.project.results_dir = str(tmp_path / "results")
    return c


def _ultralytics_defaults() -> dict:
    spec = importlib.util.find_spec("ultralytics")
    if spec is None:
        pytest.skip("ultralytics chưa cài")
    root = Path(spec.submodule_search_locations[0])
    return yaml.safe_load((root / "cfg" / "default.yaml").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- tham số


@pytest.mark.parametrize("size", ["n", "s", "m"])
def test_weight_names(size):
    assert resolve_weights(size) == f"yolo26{size}.pt"


def test_weight_naming_is_recognised_by_installed_ultralytics():
    spec = importlib.util.find_spec("ultralytics")
    if spec is None:
        pytest.skip("ultralytics chưa cài")
    src = (Path(spec.submodule_search_locations[0]) / "utils" / "downloads.py").read_text(
        encoding="utf-8"
    )
    assert "yolo26" in src


def test_every_train_arg_is_a_valid_ultralytics_key(tcfg, tmp_path):
    valid = _ultralytics_defaults()
    args = build_train_args(tcfg, tcfg.yolo_train, tmp_path / "data.yaml", tmp_path / "run")
    assert set(args) <= set(valid), sorted(set(args) - set(valid))
    tcfg2 = tcfg.model_copy(deep=True)
    tcfg2.yolo_train.device = "cpu"
    assert "device" in build_train_args(tcfg2, tcfg2.yolo_train, tmp_path / "d.yaml", tmp_path)


def test_train_args_values(tcfg, tmp_path):
    p = apply_overrides(
        tcfg.yolo_train, {"epochs": 7, "imgsz": 960, "augment": {"mosaic": 0.5, "copy_paste": 0.2}}
    )
    args = build_train_args(tcfg, p, tmp_path / "data.yaml", tmp_path / "run")
    assert args["epochs"] == 7 and args["imgsz"] == 960 and args["mosaic"] == 0.5
    assert args["seed"] == tcfg.project.seed and args["deterministic"] is True
    assert Path(args["data"]).is_absolute() and Path(args["project"]).is_absolute()
    assert "device" not in args  # None: để Ultralytics tự chọn
    assert args["fliplr"] == tcfg.yolo_train.augment.fliplr  # tăng cường mặc định lấy từ cấu hình


def test_overrides_are_validated(tcfg):
    for bad in ({"imgsz": 700}, {"model_size": "xl"}, {"epochs": 0}, {"augment": {"mosaic": 2}}):
        with pytest.raises(ValueError):
            apply_overrides(tcfg.yolo_train, bad)
    assert apply_overrides(tcfg.yolo_train, None) is tcfg.yolo_train


# ----------------------------------------------------------------------------- kiểm tra trước khi huấn luyện


def test_dataset_warnings(tcfg, mini_ds):
    p = apply_overrides(tcfg.yolo_train, {"imgsz": 960, "augment": {"copy_paste": 0.3}})
    warns, stats = check_dataset_for_training(mini_ds / "data.yaml", tcfg, p)
    text = " | ".join(warns)
    assert "copy_paste" in text and "KHÔNG có tác dụng" in text
    assert "imgsz huấn luyện 960" in text
    assert "nhóm 'small'" in text  # mini có nhiều pill nhỏ
    assert stats["splits"]["train"]["images"] > 0


def test_no_warning_noise_when_settings_are_consistent(tcfg, mini_ds):
    c = tcfg.model_copy(deep=True)
    c.yolo_train.small_object_hint_share = 1.0
    warns, _ = check_dataset_for_training(mini_ds / "data.yaml", c, c.yolo_train)
    assert not any("copy_paste" in w or "imgsz" in w or "small" in w for w in warns)


def test_broken_dataset_aborts_before_training(tcfg, mini_ds):
    lp = next((mini_ds / "labels" / "train").glob("*.txt"))
    lp.write_text("0 2.0 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(TrainingAbortError, match="Dataset có lỗi"):
        check_dataset_for_training(mini_ds / "data.yaml", tcfg, tcfg.yolo_train)
    with pytest.raises(TrainingAbortError):
        train_yolo(tcfg, mini_ds / "data.yaml", dry_run=True)
    assert not (Path(tcfg.project.results_dir) / "yolo").exists()  # chưa tạo thư mục kết quả


# ----------------------------------------------------------------------------- trích số liệu Ultralytics


class _Box:
    map50, map, mp, mr = 0.5, 0.3, 0.6, 0.4
    ap_class_index = [0, 2]

    def class_result(self, i):
        return [(0.6, 0.4, 0.5, 0.3), (0.7, 0.5, 0.6, 0.35)][i]


class _DetMetrics:
    box = _Box()
    names = {0: "pill", 1: "capsule", 2: "blister_pack"}


def test_extract_ultralytics_metrics():
    m = extract_ultralytics_metrics(_DetMetrics())
    assert (
        m["map50"] == 0.5 and m["map50_95"] == 0.3 and m["precision"] == 0.6 and m["recall"] == 0.4
    )
    assert m["per_class"]["blister_pack"] == {
        "precision": 0.7,
        "recall": 0.5,
        "ap50": 0.6,
        "ap50_95": 0.35,
    }
    assert set(m["per_class"]) == {"pill", "blister_pack"} and "ultralytics" in m["source"]


# ----------------------------------------------------------------------------- dry-run


def test_dry_run_writes_plan_config_and_git_hash_only(tcfg, mini_ds):
    res = train_yolo(
        tcfg,
        mini_ds / "data.yaml",
        overrides={"model_size": "s", "epochs": 3},
        dry_run=True,
        run_name="p",
    )
    assert res.dry_run and res.best_weights is None and not res.evals
    plan = json.loads(res.plan_path.read_text(encoding="utf-8"))
    assert (
        plan["weights_init"] == "yolo26s.pt"
        and plan["train_args"]["epochs"] == 3
        and plan["dry_run"]
    )
    assert plan["dataset"]["sha256"] and plan["dataset"]["stats"]["splits"]["train"]["images"] > 0
    assert set(plan["versions"]) >= {"ultralytics", "torch"}
    info = json.loads((res.run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert "hash" in info["git"] and info["seed"] == tcfg.project.seed
    assert (res.run_dir / "config_resolved.yaml").is_file()
    assert not (res.run_dir / "ultralytics").exists()
    with pytest.raises(TrainingAbortError, match="đã có nội dung"):
        train_yolo(tcfg, mini_ds / "data.yaml", dry_run=True, run_name="p")


# ----------------------------------------------------------------------------- huấn luyện với mô hình giả


class FakeYOLO:
    calls: list = []

    def __init__(self, weights):
        self.weights, self.trainer = weights, None

    def train(self, **args):
        FakeYOLO.calls.append((self.weights, args))
        wdir = Path(args["project"]) / args["name"] / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "best.pt").write_text("fake")
        self.trainer = SimpleNamespace(best=wdir / "best.pt", save_dir=wdir.parent)
        return _DetMetrics()


def _detector_factory(weights, ecfg):
    assert Path(weights).name == "best.pt"
    assert ecfg.yolo.conf == ecfg.eval.detection.conf_floor  # đánh giá ở conf thấp để vẽ PR
    return NoisyOracleDetector(ecfg, seed=1)


def test_train_with_injected_model_writes_everything(tcfg, mini_ds):
    FakeYOLO.calls.clear()
    res = train_yolo(tcfg, mini_ds / "data.yaml", overrides={"epochs": 2}, run_name="r",
                     model_factory=FakeYOLO, detector_factory=_detector_factory)  # fmt: skip
    assert len(FakeYOLO.calls) == 1
    weights, args = FakeYOLO.calls[0]
    assert weights == "yolo26n.pt" and args["epochs"] == 2 and args["pretrained"] is True
    assert res.best_weights and res.best_weights.name == "best.pt"
    ult = json.loads((res.run_dir / "ultralytics_val.json").read_text(encoding="utf-8"))
    assert ult["map50"] == 0.5
    assert set(res.evals) == {"val"}  # test/hard_test KHÔNG được đánh giá
    for f in ("detection_metrics.json", "detection_per_class.csv", "detection_report.md"):
        assert (res.run_dir / "eval_val" / f).is_file()
    comp = json.loads((res.run_dir / "ultralytics_vs_medtrack.json").read_text(encoding="utf-8"))
    assert comp["map50"]["ultralytics"] == 0.5 and "abs_diff_map50" in comp
    assert not (res.run_dir / "eval_test").exists()


def test_final_test_flag_is_required_for_test_split(tcfg, mini_ds):
    res = train_yolo(tcfg, mini_ds / "data.yaml", run_name="f", final_test=True,
                     model_factory=FakeYOLO, detector_factory=_detector_factory)  # fmt: skip
    assert set(res.evals) == {"val", "test"}  # mini không có hard_test
    assert any("final_test" in w for w in res.warnings)


def test_missing_best_weights_is_reported(tcfg, mini_ds):
    class NoBest(FakeYOLO):
        def train(self, **args):
            self.trainer = SimpleNamespace(best=Path(args["project"]) / "nope.pt")
            return _DetMetrics()

    with pytest.raises(TrainingAbortError, match="không thấy trọng số"):
        train_yolo(tcfg, mini_ds / "data.yaml", run_name="nb", model_factory=NoBest)


def test_mock_run_is_flagged_everywhere(tcfg, mini_ds):
    res = train_yolo(tcfg, mini_ds / "data.yaml", mock=True)
    assert res.mock and res.run_dir.name.startswith("mock_")
    assert res.best_weights.read_text(encoding="utf-8").startswith("MOCK")
    assert res.ultralytics_metrics is None and not (res.run_dir / "ultralytics_val.json").exists()
    metrics = json.loads(
        (res.run_dir / "eval_val" / "detection_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["mock"] is True and "GIẢ LẬP" in metrics["warning"]
    md = (res.run_dir / "eval_val" / "detection_report.md").read_text(encoding="utf-8")
    assert "CẢNH BÁO" in md.splitlines()[2]
    assert json.loads(res.plan_path.read_text(encoding="utf-8"))["mock"] is True


def test_real_training_without_ultralytics_gives_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(TrainingAbortError, match="--dry-run"):
        _default_model_factory("yolo26n.pt")

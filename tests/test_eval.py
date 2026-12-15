"""GĐ 6: chỉ số theo đoạn, bootstrap theo người, McNemar, ablation A-F, độ bền, báo cáo, ONNX,
lệnh tái lập một bước. Dữ liệu tổng hợp: chỉ kiểm tra đường ống."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from medtrack.cli import app
from medtrack.config import AblationModules, AppConfig, load_ablation
from medtrack.data.annotations import load_clip_npz, read_sessions_json
from medtrack.eval.bootstrap import mcnemar, paired_bootstrap, subject_bootstrap
from medtrack.eval.metrics import flag_metrics, label_segments, segmental_f1
from medtrack.eval.robustness import missing_dimensions, robustness_table
from medtrack.features.spec import GROUP_SLICES, MOUTH_REF_IDX, count_mask_violations
from medtrack.schemas import DifficultyFlag

runner = CliRunner()


# --------------------------------------------------------------------------- theo đoạn


def test_label_segments() -> None:
    assert label_segments(np.array([0, 0, 1, 1, 1, 0])) == [(0, 0, 2), (1, 2, 5), (0, 5, 6)]
    assert label_segments(np.array([])) == []


def test_segmental_f1() -> None:
    gt = np.array([0] * 10 + [1] * 10 + [0] * 10 + [2] * 10)
    assert segmental_f1(gt, gt, 3)["macro_f1"] == 1.0
    shifted = np.roll(gt, 3)  # IoU 7/13 > 0.5: vẫn khớp
    assert segmental_f1(shifted, gt, 3, iou=0.5)["per_class"][1]["tp"] == 1
    frag = gt.copy()
    frag[14] = 0  # đoạn lớp 1 vỡ làm hai: [10,14) IoU 0,4 (thừa) + [15,20) IoU 0,5 (khớp)
    r = segmental_f1(gt, frag, 3, ignore=(0,))
    assert r["per_class"][1]["n_pred"] == 2 and r["per_class"][1]["tp"] == 1
    assert r["per_class"][1]["f1"] == pytest.approx(2 / 3)
    assert 0 not in r["per_class"]
    assert segmental_f1(gt, np.zeros(40, int), 3, ignore=(0,))["macro_f1"] == 0.0


def test_flag_metrics() -> None:
    c, r = DifficultyFlag.COUGH, DifficultyFlag.RETRY
    m = flag_metrics([{c}, {c, r}, set()], [{c}, {c}, {r}])
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["exact_match"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- bootstrap


def test_subject_bootstrap_resamples_people() -> None:
    subjects = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    vals = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1], float)
    seen: list[np.ndarray] = []

    def fn(idx: np.ndarray) -> float:
        seen.append(idx)
        return float(vals[idx].mean())

    ci = subject_bootstrap(subjects, fn, n=200, seed=0)
    assert ci.point == pytest.approx(2 / 3) and ci.lo <= ci.point <= ci.hi
    # Giá trị theo người là 1, 0, 1: mẫu (b, b, b) có xác suất 1/27 > 2,5% -> cận dưới 0.
    assert ci.lo == pytest.approx(0.0) and ci.hi == pytest.approx(1.0)
    for idx in seen[1:]:  # mỗi người góp đủ cả 3 phiên của mình
        assert len(idx) == 9 and all((idx[i : i + 3] // 3 == idx[i] // 3).all() for i in (0, 3, 6))
    again = subject_bootstrap(subjects, lambda i: float(vals[i].mean()), n=200, seed=0)
    assert again == ci
    with pytest.raises(ValueError):
        subject_bootstrap([], fn, 10, 0)


def test_paired_bootstrap() -> None:
    subjects = [f"s{i // 2}" for i in range(20)]
    a = np.array([0, 1] * 10, float)
    same = paired_bootstrap(subjects, lambda i: a[i].mean(), lambda i: a[i].mean(), 200, 0)
    assert same.diff.point == 0 and same.p_value == 1.0
    better = paired_bootstrap(subjects, lambda i: a[i].mean(), lambda i: 1.0, 200, 0)
    assert better.diff.lo > 0 and better.p_value < 0.05


def test_mcnemar() -> None:
    a = [True] * 10 + [False] * 8
    b = [True] * 18
    r = mcnemar(a, b)
    assert (r["b"], r["c"]) == (0, 8) and r["p_value"] == pytest.approx(2 / 256)
    assert mcnemar(a, a)["p_value"] == 1.0
    big = mcnemar([True] * 40 + [False] * 40, [False] * 40 + [True] * 40)
    assert big["method"] == "chi2_cc" and big["p_value"] > 0.5
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


# --------------------------------------------------------------------------- ablation


def test_ablation_yaml_matches_spec(cfg: AppConfig) -> None:
    m = {n: load_ablation(n).modules for n in "ABCDEF"}
    assert not m["A"].mediapipe and m["B"].mediapipe and not m["B"].tcn and m["C"].tcn
    assert m["D"].vlm == "selective" and m["E"].vlm == "full_clip" and not m["E"].fsm
    assert m["F"].difficulty == "gbm" and m["C"].difficulty == "rule"


def test_mask_modules(cfg: AppConfig, synthetic_root) -> None:
    from medtrack.eval.ablation import mask_modules

    r = read_sessions_json(synthetic_root / cfg.data.sessions_file)[0]
    clip = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz")
    a = mask_modules(clip, AblationModules(yolo=True, mediapipe=False))
    for g in ("face", "hand", "pose"):
        assert np.all(a.features[:, GROUP_SLICES[g]] == 0)
    assert np.all(a.masks[:, 1:] == 0) and np.array_equal(a.masks[:, 0], clip.masks[:, 0])
    assert np.all(a.features[:, MOUTH_REF_IDX] == 0)
    assert count_mask_violations(a.features, a.masks) == 0
    assert np.array_equal(clip.features, load_clip_npz(  # bản gốc không bị sửa
        synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz").features)  # fmt: skip
    e = mask_modules(clip, AblationModules(yolo=False, mediapipe=True))
    assert np.all(e.features[:, GROUP_SLICES["yolo"]] == 0) and np.all(e.masks[:, 0] == 0)


@pytest.fixture(scope="module")
def models(cfg: AppConfig, synthetic_root, tmp_path_factory) -> dict[str, Path]:
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from medtrack.train.train_session import train_session
    from medtrack.train.train_tcn import train_tcn

    out = tmp_path_factory.mktemp("abl")
    small = cfg.model_copy(deep=True)
    small.tcn = small.tcn.model_copy(update={"channels": 32, "norm_groups": 8})
    tcn = train_tcn(synthetic_root, out / "t", small, max_epochs=15, log=lambda s: None)
    train_session(synthetic_root, out / "s", cfg, models=("gbm",), action_source="tcn",
                  tcn_checkpoint=tcn.checkpoint, log=lambda s: None)  # fmt: skip
    return {"tcn": tcn.checkpoint, "gbm": out / "s" / "models" / "gbm.pkl"}


@pytest.fixture(scope="module")
def report(cfg: AppConfig, synthetic_root, models):
    from medtrack.eval.ablation import run_ablation

    c = cfg.model_copy(deep=True)
    c.eval.bootstrap_resamples = 100
    return c, run_ablation(synthetic_root, c, tcn=models["tcn"], gbm=models["gbm"],
                           mock_vlm=True, final_test=True, log=lambda s: None)  # fmt: skip


def test_ablation_runs_all_configs(report) -> None:
    cfg, rep = report
    assert [c.name for c in rep.configs] == list("ABCDEF")
    assert all(c.status == "ok" for c in rep.configs)
    assert rep.eval_splits == ("test", "hard_test") and rep.synthetic
    for c in rep.configs:
        assert c.metrics["n"] == 24  # 3 người x 8 kịch bản
        ci = c.ci["macro_f1"]
        assert ci.lo - 1e-9 <= ci.point <= ci.hi + 1e-9
    d, e = rep.get("D"), rep.get("E")
    assert d.metrics["n_vlm_calls"] > 0 and e.metrics["n_vlm_calls"] == 24
    assert any("GIẢ LẬP" in n for n in d.notes)
    assert (
        "segmental_f1_iou" in rep.get("C").metrics
        and "segmental_f1_iou" not in rep.get("B").metrics
    )
    # Không có MediaPipe thì không có tham chiếu miệng: FSM của A luôn ra cùng một kết luận, nên
    # A chỉ đoán được một nhãn cố định (gate học trên val chọn lớp nào cũng vậy).
    assert len({r["y_pred"] for r in rep.get("A").rows}) == 1
    # Thêm TCN giúp ích trên dữ liệu tổng hợp (kiểm tra đường ống, không phải kết quả khoa học).
    assert rep.get("C").metrics["macro_f1"] > rep.get("B").metrics["macro_f1"]


def test_ablation_pairs(report) -> None:
    _, rep = report
    pairs = {(p["a"], p["b"]): p for p in rep.pairs}
    assert set(pairs) == {("A", "B"), ("B", "C"), ("C", "D"), ("C", "F"), ("E", "D")}
    for p in pairs.values():
        assert p["n"] == 24 and 0 <= p["p_bootstrap"] <= 1 and 0 <= p["mcnemar"]["p_value"] <= 1


def test_ablation_skips_without_requirements(cfg: AppConfig, synthetic_root) -> None:
    from medtrack.eval.ablation import run_ablation

    c = cfg.model_copy(deep=True)
    c.eval.bootstrap_resamples = 20
    rep = run_ablation(synthetic_root, c, ("B", "C", "D", "E", "F"), log=lambda s: None)
    status = {r.name: (r.status, r.reason) for r in rep.configs}
    assert status["B"][0] == "ok"
    assert status["C"] == ("skipped", "cần checkpoint TCN (--tcn)")
    assert status["D"] == ("skipped", "cần checkpoint TCN (--tcn)")
    assert "TCN" in status["F"][1]
    # vlm.backend mặc định là mock: E chạy được nhưng được ghi rõ là VLM giả lập.
    e = rep.get("E")
    assert e.status == "ok" and any("GIẢ LẬP" in n for n in e.notes)
    assert rep.eval_splits == ("val",)  # chưa --final-test


def test_report_files(report, tmp_path) -> None:
    from medtrack.eval.report import write_report

    cfg, rep = report
    path = write_report(rep, tmp_path, cfg)
    text = path.read_text(encoding="utf-8")
    assert "DỮ LIỆU TỔNG HỢP" in text and "bootstrap lấy mẫu lại THEO NGƯỜI" in text
    assert "## Độ bền (cấu hình F)" in text
    for name in ("ablation.csv", "pairs.csv", "robustness.csv", "predictions.csv", "metrics.json"):
        assert (tmp_path / name).is_file(), name
    with (tmp_path / "ablation.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["config"] for r in rows] == list("ABCDEF")
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert set(m["configs"]) == set("ABCDEF") and m["final_test"]
    if pytest.importorskip("matplotlib"):
        assert (tmp_path / "figures" / "ablation_macro_f1.png").is_file()
        assert (tmp_path / "figures" / "confusion_C.png").is_file()


def test_robustness_table(report) -> None:
    cfg, rep = report
    rows = rep.get("F").rows
    tab = robustness_table(rows, cfg, rep.train_pill_types)
    dims = {r["dimension"] for r in tab}
    assert dims == {"lighting", "camera_angle", "person", "pill", "accessories"}
    for d in dims:
        assert sum(r["n"] for r in tab if r["dimension"] == d) == len(rows)
    assert {r["value"] for r in tab if r["dimension"] == "person"} == {
        "test", "người giữ riêng (hard_test)"}  # fmt: skip
    assert "accessories" in missing_dimensions(tab)  # dữ liệu tổng hợp không có phụ kiện
    new = robustness_table(rows, cfg, set())  # không có thuốc nào trong train -> tất cả là mới
    assert {r["value"] for r in new if r["dimension"] == "pill"} == {"thuốc mới"}


def test_robustness_accessories_slice(report) -> None:
    cfg, rep = report
    rows = [dict(r) for r in rep.get("C").rows]
    for r in rows[:5]:
        r["accessories"] = ["mask"]
    tab = robustness_table(rows, cfg, rep.train_pill_types)
    acc = {r["value"]: r["n"] for r in tab if r["dimension"] == "accessories"}
    assert acc == {"mask": 5, "none": len(rows) - 5}


# --------------------------------------------------------------------------- ONNX


def test_export_tcn_onnx(models, tmp_path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from medtrack.train.export_onnx import export_tcn, write_export_report

    r = export_tcn(models["tcn"], tmp_path / "tcn.onnx", warmup=1, repeats=3, log=lambda s: None)
    assert r["matches"] and r["max_abs_diff_vs_torch"] < 1e-3 and (tmp_path / "tcn.onnx").is_file()
    assert {"torch_cpu", "onnxruntime_cpu"} <= set(r["speed_batch1"])
    rep = json.loads(write_export_report([r], tmp_path).read_text(encoding="utf-8"))
    assert rep["machine"]["platform"] and rep["models"][0]["model"] == "tcn"


def test_export_yolo_wiring(tmp_path) -> None:
    """Không có trọng số YOLO26 ở đây: thay bằng lớp giả xuất một mô hình conv nhỏ."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from medtrack.train.export_onnx import export_yolo

    calls = {}

    class FakeYOLO:
        def __init__(self, w):
            calls["weights"] = w

        def export(self, format: str, imgsz: int) -> str:  # noqa: A002
            calls["args"] = (format, imgsz)
            p = tmp_path / "fake.onnx"
            torch.onnx.export(torch.nn.Conv2d(3, 4, 3), (torch.zeros(1, 3, imgsz, imgsz),),
                              str(p), dynamo=False)  # fmt: skip
            return str(p)

    r = export_yolo("yolo26n.pt", 64, warmup=1, repeats=2, yolo_cls=FakeYOLO)
    assert calls == {"weights": "yolo26n.pt", "args": ("onnx", 64)}
    assert "onnxruntime_cpu" in r["speed_batch1"]


# --------------------------------------------------------------------------- CLI + tái lập


def test_cli_ablation_and_export_errors(synthetic_root, tmp_path) -> None:
    r = runner.invoke(app, ["ablation", str(synthetic_root), "--configs", "A,Z"])
    assert r.exit_code == 2
    r = runner.invoke(app, ["export-onnx"])
    assert r.exit_code == 2
    r = runner.invoke(app, ["ablation", str(synthetic_root), "--configs", "B",
                            "--resamples", "20", "--out", str(tmp_path)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert (tmp_path / "ablation.md").is_file() and "B: macro-F1" in r.output


def _strip_time(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return [{k: v for k, v in row.items() if k != "time_ms"} for row in csv.DictReader(fh)]


def test_reproduce_is_deterministic(cfg: AppConfig, tmp_path) -> None:
    """Một lệnh tái lập toàn bộ; chạy hai lần cùng seed cho cùng dự đoán (trừ thời gian đo)."""
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    r1 = runner.invoke(app, ["reproduce", "--out", str(tmp_path / "a"), "--max-epochs", "2",
                             "--no-onnx"])  # fmt: skip
    assert r1.exit_code == 0, r1.output
    for step in range(1, 8):
        assert f"[{step}/7]" in r1.output
    for f in ("SUMMARY.md", "ablation/ablation.md", "tcn/best.pt", "session/models/gbm.pkl",
              "fusion/fusion_params.json", "run_info.json"):  # fmt: skip
        assert (tmp_path / "a" / f).is_file(), f
    r2 = runner.invoke(app, ["reproduce", "--out", str(tmp_path / "b"), "--max-epochs", "2",
                             "--no-onnx"])  # fmt: skip
    assert r2.exit_code == 0, r2.output
    pa, pb = (tmp_path / x / "ablation" / "predictions.csv" for x in "ab")
    assert _strip_time(pa) == _strip_time(pb)


def test_open_camera_falls_back_to_dshow() -> None:
    cv2 = pytest.importorskip("cv2")
    from medtrack.runtime.realtime import CAMERA_HINT, open_camera

    made = []

    class FakeCap:
        def __init__(self, idx, api=None):
            self.api = api
            made.append(api)

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self):
            return (self.api == cv2.CAP_DSHOW, None)  # MSMF mở được nhưng không có hình

        def release(self) -> None:
            pass

    cap = open_camera(0, windows=True, capture_cls=FakeCap)
    assert cap.api == cv2.CAP_DSHOW and made == [None, cv2.CAP_DSHOW]
    with pytest.raises(RuntimeError, match="Privacy"):
        open_camera(0, windows=False, capture_cls=FakeCap)
    assert "Zoom" in CAMERA_HINT


def test_report_warns_not_to_interpret_mock_vlm(report, tmp_path) -> None:
    from medtrack.eval.report import mock_vlm_warnings, write_report

    cfg, rep = report
    w = mock_vlm_warnings(rep)
    assert len(w) == 1 and "D, E" in w[0] and "KHÔNG nói gì" in w[0]
    text = write_report(rep, tmp_path, cfg).read_text(encoding="utf-8")
    assert text.count("dùng VLM GIẢ LẬP") >= 2  # trên bảng so sánh cặp và cuối báo cáo

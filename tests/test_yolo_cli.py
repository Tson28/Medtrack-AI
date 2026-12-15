import json
import sys

import pytest

pytest.importorskip("cv2")
from typer.testing import CliRunner  # noqa: E402

from medtrack.cli import app  # noqa: E402
from medtrack.data.cvat_to_yolo import parse_cvat_xml, write_cvat_xml  # noqa: E402
from medtrack.data.splits import read_splits  # noqa: E402

runner = CliRunner()
LABELS = ["pill", "capsule", "blister_pack", "pill_bottle", "cup", "spoon", "straw", "hand"]


def run(*args, code=0):
    res = runner.invoke(app, list(args))
    assert res.exit_code == code, f"{args} -> {res.exit_code}\n{res.output}"
    return res.output


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # kết quả huấn luyện ghi vào ./results
    return tmp_path


def test_two_round_active_learning_workflow(workdir):
    # ---------------- vòng 1
    out = run("yolo", "make-mini", "raw1", "--subjects", "6", "--images-per-subject", "3")
    assert "ảnh GIẢ" in out
    out = run(
        "yolo",
        "cvat-to-yolo",
        "--xml",
        "raw1/annotations.xml",
        "--images",
        "raw1/images",
        "--out",
        "ds",
    )
    assert "18 ảnh" in out and "Validate: 0 lỗi" in out and (workdir / "ds" / "data.yaml").is_file()
    round1 = read_splits("ds/splits.json").subject_to_split()
    assert len(round1) == 6 and set(round1.values()) == {"train", "val", "test"}
    assert "0 lỗi" in run("yolo", "validate", "ds")

    out = run("yolo", "train", "--data", "ds/data.yaml", "--model-size", "s", "--imgsz", "960",
              "--epochs", "5", "--mosaic", "0.5", "--dry-run", "--run-name", "plan")  # fmt: skip
    plan = json.loads((workdir / "results/yolo/plan/train_plan.json").read_text(encoding="utf-8"))
    assert (
        plan["weights_init"] == "yolo26s.pt"
        and plan["train_args"]["imgsz"] == 960
        and "dry-run" in out
    )

    out = run(
        "yolo", "train", "--data", "ds/data.yaml", "--epochs", "1", "--mock", "--run-name", "m1"
    )
    assert (
        "GIẢ LẬP" in out
        and "mAP50" in out
        and "small" in out
        and "medium" in out
        and "large" in out
    )
    md = (workdir / "results/yolo/m1/eval_val/detection_report.md").read_text(encoding="utf-8")
    assert "CẢNH BÁO" in md and "Theo nhóm kích thước" in md

    assert "GIẢ LẬP" in run("yolo", "eval", "--data", "ds/data.yaml", "--out", "ev", "--mock")
    out = run(
        "yolo",
        "eval",
        "--data",
        "ds/data.yaml",
        "--out",
        "ev_t",
        "--mock",
        "--split",
        "test",
        code=2,
    )
    assert "--final-test" in out and not (workdir / "ev_t").exists()
    run(
        "yolo",
        "eval",
        "--data",
        "ds/data.yaml",
        "--out",
        "ev_t",
        "--mock",
        "--split",
        "test",
        "--final-test",
    )

    # ---------------- vòng 2: ảnh MỚI, người MỚI
    run("yolo", "make-mini", "raw2", "--subjects", "4", "--images-per-subject", "6", "--seed", "7",
        "--subject-offset", "20")  # fmt: skip
    out = run("yolo", "prelabel", "--images", "raw2/images", "--out", "pre2", "--mock", "--budget", "8",
              "--splits", "ds/splits.json", "--labeled", "ds")  # fmt: skip
    assert "GIẢ LẬP" in out and "Chọn 8 ảnh" in out
    selected = (workdir / "pre2" / "selected_images.txt").read_text(encoding="utf-8").split()
    assert len(selected) == 8 and len(list((workdir / "pre2" / "selected_images").iterdir())) == 8

    # người gán nhãn "sửa lại": dùng nhãn thật của ảnh được chọn thay cho nhãn tiền gán
    gt = {i.basename: i for i in parse_cvat_xml("raw2/annotations.xml")}
    write_cvat_xml(
        "corrected.xml",
        [
            (n, gt[n].width, gt[n].height, [(b.label, b.xyxy) for b in gt[n].boxes])
            for n in selected
        ],
        LABELS,
    )
    out = run("yolo", "cvat-to-yolo", "--xml", "corrected.xml", "--images", "pre2/selected_images",
              "--out", "ds", "--new-subject-split", "train")  # fmt: skip
    assert "Validate: 0 lỗi" in out
    round2 = read_splits("ds/splits.json").subject_to_split()
    assert {k: round2[k] for k in round1} == round1, "người của vòng 1 không được đổi tập"
    new_subjects = set(round2) - set(round1)
    assert new_subjects and all(round2[s] == "train" for s in new_subjects)
    n_train = len(list((workdir / "ds/images/train").iterdir()))
    assert n_train == 12 + 8  # 12 ảnh train vòng 1 + 8 ảnh chọn ở vòng 2
    for sp in ("val", "test"):
        assert len(list((workdir / f"ds/images/{sp}").iterdir())) == 3  # val/test không đổi

    run("yolo", "train", "--data", "ds/data.yaml", "--epochs", "1", "--mock", "--run-name", "m2")
    out = run("yolo", "copy-paste", "--data", "ds", "--n", "5")
    assert "ảnh ghép" in out and "0 lỗi" in out


# ----------------------------------------------------------------------------- đường lỗi


def test_cvat_to_yolo_rejects_bad_labels_without_writing(workdir):
    run("yolo", "make-mini", "raw", "--subjects", "4")
    xml = workdir / "raw" / "annotations.xml"
    xml.write_text(
        xml.read_text(encoding="utf-8").replace('label="cup"', 'label="Mug"'), encoding="utf-8"
    )
    out = run(
        "yolo", "cvat-to-yolo", "--xml", str(xml), "--images", "raw/images", "--out", "ds", code=1
    )
    assert "'Mug'" in out and "chưa ghi tệp nào" in out and not (workdir / "ds").exists()


def test_cvat_to_yolo_bad_inputs_exit_2(workdir):
    out = run("yolo", "cvat-to-yolo", "--xml", "nope.xml", "--images", ".", "--out", "ds", code=2)
    assert "Lỗi" in out
    (workdir / "video.xml").write_text(
        "<annotations><track id='0'/></annotations>", encoding="utf-8"
    )
    out = run("yolo", "cvat-to-yolo", "--xml", "video.xml", "--images", ".", "--out", "ds", code=2)
    assert "track" in out


def test_dry_run_conversion_writes_nothing(workdir):
    run("yolo", "make-mini", "raw", "--subjects", "6")
    out = run("yolo", "cvat-to-yolo", "--xml", "raw/annotations.xml", "--images", "raw/images",
              "--out", "ds", "--dry-run")  # fmt: skip
    assert "dry-run" in out and not (workdir / "ds").exists()


def test_train_errors_are_actionable(workdir, monkeypatch):
    run("yolo", "make-mini", "raw", "--subjects", "6")
    run(
        "yolo",
        "cvat-to-yolo",
        "--xml",
        "raw/annotations.xml",
        "--images",
        "raw/images",
        "--out",
        "ds",
    )
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    out = run("yolo", "train", "--data", "ds/data.yaml", "--run-name", "real", code=2)
    assert "--dry-run" in out and "--mock" in out
    out = run("yolo", "train", "--data", "ds/data.yaml", "--model-size", "xl", "--dry-run", code=2)
    assert "không hợp lệ" in out
    next((workdir / "ds/labels/train").glob("*.txt")).write_text("0 3 3 3 3\n", encoding="utf-8")
    out = run("yolo", "train", "--data", "ds/data.yaml", "--dry-run", "--run-name", "bad", code=2)
    assert "Dataset có lỗi" in out and not (workdir / "results/yolo/bad").exists()
    run("yolo", "validate", "ds", code=1)


def test_eval_and_prelabel_need_weights_or_mock(workdir):
    run("yolo", "make-mini", "raw", "--subjects", "6")
    run(
        "yolo",
        "cvat-to-yolo",
        "--xml",
        "raw/annotations.xml",
        "--images",
        "raw/images",
        "--out",
        "ds",
    )
    assert "--weights" in run("yolo", "eval", "--data", "ds/data.yaml", "--out", "e", code=2)
    assert "--weights" in run("yolo", "prelabel", "--images", "raw/images", "--out", "p", code=2)
    assert "Lỗi" in run("yolo", "prelabel", "--images", "nowhere", "--out", "p", "--mock", code=2)


def test_copy_paste_cli_flags_inert_option_in_plan(workdir):
    run("yolo", "make-mini", "raw", "--subjects", "6")
    run(
        "yolo",
        "cvat-to-yolo",
        "--xml",
        "raw/annotations.xml",
        "--images",
        "raw/images",
        "--out",
        "ds",
    )
    out = run(
        "yolo",
        "train",
        "--data",
        "ds/data.yaml",
        "--copy-paste",
        "0.5",
        "--dry-run",
        "--run-name",
        "cp",
    )
    assert "KHÔNG có tác dụng" in out and "medtrack yolo copy-paste" in out

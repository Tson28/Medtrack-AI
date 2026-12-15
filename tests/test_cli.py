import json
from pathlib import Path

from typer.testing import CliRunner

from medtrack.cli import app
from medtrack.data.splits import read_splits

runner = CliRunner()


def test_synthetic_command_end_to_end(tmp_path: Path):
    """Nghiệm thu: một lệnh tạo 10 người giả x mọi kịch bản, chia theo người, validate sạch."""
    out = tmp_path / "syn"
    res = runner.invoke(app, ["synthetic", str(out), "--subjects", "10", "--seed", "0"])
    assert res.exit_code == 0, res.output
    assert "80 phiên" in res.output and "10 người giả" in res.output
    assert "Validate: 0 lỗi" in res.output
    split = read_splits(out / "splits.json")
    split.assert_disjoint()
    assert len(split.all_subjects) == 10
    info = json.loads((out / "run" / "run_info.json").read_text(encoding="utf-8"))
    assert info["seed"] == 0 and "hash" in info["git"]
    assert (out / "run" / "config_resolved.yaml").is_file()


def test_synthetic_is_reproducible(tmp_path: Path):
    for name in ("a", "b"):
        assert (
            runner.invoke(
                app, ["synthetic", str(tmp_path / name), "--subjects", "4", "--seed", "3"]
            ).exit_code
            == 0
        )
    for f in ("annotations.csv", "sessions.json", "splits.json"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_validate_command_exit_code_on_error(synthetic_root: Path, mutable_root: Path):
    assert runner.invoke(app, ["validate", str(synthetic_root)]).exit_code == 0
    (mutable_root / "clips" / "subj_000_S1_00.npz").unlink()
    res = runner.invoke(app, ["validate", str(mutable_root)])
    assert res.exit_code == 1 and "Thiếu tệp clip" in res.output


def test_split_command(mutable_root: Path):
    (mutable_root / "splits.json").unlink()
    res = runner.invoke(app, ["split", str(mutable_root), "--seed", "0"])
    assert res.exit_code == 0 and "hard_test=1" in res.output
    read_splits(mutable_root / "splits.json").assert_disjoint()


def test_show_config():
    res = runner.invoke(app, ["show-config"])
    assert res.exit_code == 0 and "fusion:" in res.output and "fsm:" in res.output

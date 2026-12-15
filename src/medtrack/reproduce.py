"""Tái lập toàn bộ đường ống trên dữ liệu TỔNG HỢP bằng một lệnh, có seed.

    sinh dữ liệu S1-S8 -> chia theo người -> validate -> TCN -> mô hình khó nuốt (trên dự đoán TCN)
    -> decision gate (val) -> ablation A-F trên test/hard_test (một lần) -> độ bền -> báo cáo
    -> xuất TCN sang ONNX + đo tốc độ (nếu có onnxruntime)

Mọi tệp nằm dưới ``out``; ``out/SUMMARY.md`` liệt kê kết quả. Các con số chỉ kiểm tra đường ống.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

from medtrack.config import AppConfig
from medtrack.data.splits import build_splits, write_splits
from medtrack.data.synthetic import generate_dataset
from medtrack.data.validate import validate_dataset
from medtrack.runinfo import seed_everything, snapshot_run
from medtrack.train.train_tcn import SYNTHETIC_WARNING


def reproduce(
    out: str | Path,
    cfg: AppConfig,
    subjects: int | None = None,
    max_epochs: int | None = None,
    mock_vlm: bool = True,
    onnx: bool = True,
    config_dir: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Chạy hết các bước; trả đường dẫn SUMMARY.md."""
    from medtrack.eval.ablation import run_ablation
    from medtrack.eval.report import write_report
    from medtrack.runtime.session import load_models
    from medtrack.train.fit_fusion import fit_fusion
    from medtrack.train.train_session import train_session
    from medtrack.train.train_tcn import train_tcn

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.project.seed
    seed_everything(seed)
    quiet = lambda s: None  # noqa: E731

    data = out / "data"
    log(f"[1/7] Sinh dữ liệu tổng hợp (seed {seed})")
    records = generate_dataset(cfg, data, n_subjects=subjects, seed=seed)
    write_splits(data / cfg.data.splits_file, build_splits(cfg.data, records, seed))
    rep = validate_dataset(data, cfg)
    if not rep.ok:
        raise RuntimeError("Dữ liệu tổng hợp không qua validate:\n" + rep.format())

    log("[2/7] Huấn luyện TCN")
    tcn = train_tcn(data, out / "tcn", cfg, max_epochs=max_epochs, log=quiet)
    log(f"      epoch tốt nhất {tcn.best_epoch}, macro-F1 val {tcn.best_val_macro_f1:.3f}")

    log("[3/7] Huấn luyện mô hình khó nuốt (trên dự đoán TCN)")
    sess = train_session(data, out / "session", cfg, action_source="tcn",
                         tcn_checkpoint=tcn.checkpoint, log=quiet)  # fmt: skip
    gbm = out / "session" / "models" / "gbm.pkl"
    if "gbm" in sess.skipped:
        raise RuntimeError(f"Không huấn luyện được GBM: {sess.skipped['gbm']}")

    log("[4/7] Chọn tham số decision gate trên val")
    models = load_models(cfg, tcn=tcn.checkpoint, difficulty=gbm)
    fit_fusion(data, out / "fusion", cfg, models, action_source="tcn", log=quiet)

    log("[5/7] Ablation A-F trên test + hard_test (một lần)")
    ab = run_ablation(data, cfg, tcn=tcn.checkpoint, gbm=gbm, mock_vlm=mock_vlm,
                      final_test=True, config_dir=config_dir, log=log)  # fmt: skip

    log("[6/7] Độ bền + báo cáo")
    table = write_report(ab, out / "ablation", cfg)

    onnx_note = "bỏ qua (thiếu onnxruntime/onnx: pip install -e '.[onnx]')"
    if onnx and importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"):
        from medtrack.train.export_onnx import export_tcn, write_export_report

        log("[7/7] Xuất TCN sang ONNX + đo tốc độ")
        r = export_tcn(tcn.checkpoint, out / "onnx" / "tcn.onnx", log=quiet)
        onnx_note = str(write_export_report([r], out / "onnx"))
    else:
        log("[7/7] Xuất ONNX: " + onnx_note)

    snapshot_run(cfg, out, command=f"medtrack reproduce --out {out}")
    summary = out / "SUMMARY.md"
    summary.write_text(
        "\n".join([
            "# Tái lập đường ống medtrack trên dữ liệu tổng hợp", "",
            f"> **{SYNTHETIC_WARNING}**", "",
            f"- Seed: {seed}; số người giả: {len({r.subject_id for r in records})}",
            f"- Bảng ablation + độ bền: `{table.relative_to(out)}`",
            "- TCN: `tcn/report.md`; khó nuốt: `session/report.md`; gate: `fusion/report.md`",
            f"- ONNX: {onnx_note}",
            "- Cấu hình + git hash: `config_resolved.yaml`, `run_info.json`",
        ]) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    return summary

"""Xuất kết quả ablation/độ bền: bảng Markdown + CSV, JSON đầy đủ và hình (nếu có matplotlib).

<out>/ablation.md, ablation.csv          bảng chính (CI 95% theo người)
<out>/pairs.csv                          so sánh cặp
<out>/robustness.csv                     lát cắt cho mọi cấu hình
<out>/predictions.csv                    dự đoán từng phiên của từng cấu hình
<out>/metrics.json                       mọi chỉ số
<out>/figures/confusion_<cfg>.png, ablation_macro_f1.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from medtrack.eval.ablation import AblationReport, summary_rows
from medtrack.eval.robustness import missing_dimensions, robustness_table
from medtrack.schemas import Outcome
from medtrack.train.train_tcn import SYNTHETIC_WARNING


def md_table(rows: list[dict[str, Any]], cols: list[str] | None = None) -> str:
    """Bảng Markdown từ danh sách từ điển."""
    if not rows:
        return "_(không có dữ liệu)_\n"
    cols = cols or list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k.value if isinstance(k, Outcome) else k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, set):
        return sorted(_jsonable(v) for v in x)
    if hasattr(x, "value"):
        return x.value
    if hasattr(x, "fmt") and hasattr(x, "point"):
        return {"point": x.point, "lo": x.lo, "hi": x.hi, "n_resamples": x.n_resamples}
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return _jsonable(vars(x))
    return x


def _figures(rep: AblationReport, out: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    made = []
    ok = [c for c in rep.configs if c.status == "ok"]
    if ok:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ci = [c.ci["macro_f1"] for c in ok]
        ax.bar([c.name for c in ok], [v.point for v in ci], color="#4C78A8")
        ax.errorbar(
            [c.name for c in ok], [v.point for v in ci],
            yerr=[[v.point - v.lo for v in ci], [v.hi - v.point for v in ci]],
            fmt="none", ecolor="black", capsize=4,
        )  # fmt: skip
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("macro-F1 (CI 95% theo người)")
        ax.set_title("Ablation" + (" — DỮ LIỆU TỔNG HỢP" if rep.synthetic else ""))
        fig.tight_layout()
        fig.savefig(fig_dir / "ablation_macro_f1.png", dpi=120)
        plt.close(fig)
        made.append("figures/ablation_macro_f1.png")
    for c in ok:
        cm = c.metrics["confusion"]
        labels = [lab[:10] for lab in c.metrics["labels"]]
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for i, row in enumerate(cm):
            for j, v in enumerate(row):
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=8)
        ax.set_xlabel("dự đoán")
        ax.set_ylabel("thật")
        ax.set_title(f"Cấu hình {c.name}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"confusion_{c.name}.png", dpi=120)
        plt.close(fig)
        made.append(f"figures/confusion_{c.name}.png")
    return made


def mock_vlm_warnings(rep: AblationReport) -> list[str]:
    """Cảnh báo không được diễn giải D, E khi chúng dùng VLM giả lập."""
    mock = [
        c.name for c in rep.configs if c.status == "ok" and any("GIẢ LẬP" in n for n in c.notes)
    ]
    if not mock:
        return []
    return [
        f"**{', '.join(mock)} dùng VLM GIẢ LẬP**: chênh lệch giữa các cấu hình này và C "
        "KHÔNG nói gì về giá trị của VLM. Khác biệt (nếu có) đến từ việc decision gate "
        "chọn tham số khác khi có thêm VLM, không phải từ thông tin VLM. "
        "Chỉ diễn giải D và E khi chạy với VLM thật."
    ]


def write_report(rep: AblationReport, out: str | Path, cfg, main_config: str = "F") -> Path:  # noqa: ANN001
    """Ghi mọi tệp kết quả; trả đường dẫn ablation.md."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = summary_rows(rep)
    write_csv(out / "ablation.csv", summary)
    pairs = [
        {
            "so_sanh": f"{p['b']} vs {p['a']}",
            "n": p["n"],
            "hieu_macro_f1": p["diff_macro_f1"].fmt(),
            "p_bootstrap": f"{p['p_bootstrap']:.3f}",
            "mcnemar_b_c": f"{p['mcnemar']['b']}/{p['mcnemar']['c']}",
            "p_mcnemar": f"{p['mcnemar']['p_value']:.3f}",
        }  # fmt: skip
        for p in rep.pairs
    ]
    write_csv(out / "pairs.csv", pairs) if pairs else None
    rob_all = []
    for c in rep.configs:
        if c.status == "ok":
            for r in robustness_table(c.rows, cfg, rep.train_pill_types):
                rob_all.append({"config": c.name, **r})
    if rob_all:
        write_csv(out / "robustness.csv", rob_all)
    preds = [
        {
            "config": c.name,
            **{
                k: (
                    sorted(f.value for f in v)
                    if isinstance(v, set)
                    else (v.value if hasattr(v, "value") else v)
                )
                for k, v in r.items()
                if k != "segmental"
            },
        }  # fmt: skip
        for c in rep.configs
        for r in c.rows
    ]
    if preds:
        write_csv(out / "predictions.csv", preds)
    (out / "metrics.json").write_text(
        json.dumps(
            _jsonable(
                {
                    "synthetic_data": rep.synthetic,
                    "final_test": rep.final_test,
                    "eval_splits": rep.eval_splits,
                    "configs": {
                        c.name: {
                            "status": c.status,
                            "reason": c.reason,
                            "notes": c.notes,
                            "metrics": c.metrics,
                            "ci": c.ci,
                            "params": c.params,
                            "vlm": c.vlm,
                        }
                        for c in rep.configs
                    },
                    "pairs": rep.pairs,
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),  # fmt: skip
        encoding="utf-8",
    )
    figs = _figures(rep, out)

    main = rep.get(main_config)
    if main is None or main.status != "ok":
        main = next((c for c in reversed(rep.configs) if c.status == "ok"), None)
    lines = ["# Ablation A-F và độ bền", ""]
    if rep.synthetic:
        lines += [f"> **{SYNTHETIC_WARNING}**", ""]
    lines += [
        f"- Tập đánh giá: {', '.join(rep.eval_splits)}"
        + (
            ""
            if rep.final_test
            else " (chưa --final-test: decision gate học trên chính val, lạc quan)"
        ),
        "- Khoảng tin cậy 95%: bootstrap lấy mẫu lại THEO NGƯỜI "
        f"({cfg.eval.bootstrap_resamples} lần).",
        "",
        "## Bảng chính",
        "",
        md_table(summary),
        "## So sánh cặp (B thêm một khối so với A)",
        "",
        *[f"> {w}\n" for w in mock_vlm_warnings(rep)],
        md_table(pairs) if pairs else "_(không đủ cấu hình)_\n",
        "p_bootstrap: paired bootstrap theo người (phép chính). McNemar coi các phiên độc lập.",
        "",
    ]
    if main is not None:
        rob = robustness_table(main.rows, cfg, rep.train_pill_types)
        miss = missing_dimensions(rob)
        rob_fmt = [
            {
                **r,
                "macro_f1": f"{r['macro_f1']:.3f}",
                "accuracy": f"{r['accuracy']:.3f}",
                "delta_macro_f1": f"{r['delta_macro_f1']:+.3f}",
                "few_samples": "ít mẫu" if r["few_samples"] else "",
            }
            for r in rob
        ]
        lines += [f"## Độ bền (cấu hình {main.name})", "", md_table(rob_fmt)]
        if miss:
            lines += [
                f"Chiều chỉ có một giá trị trong dữ liệu (không so sánh được): {', '.join(miss)}.",
                "",
            ]
    for c in rep.configs:
        if c.notes:
            lines.append(f"- {c.name}: " + "; ".join(c.notes))
    lines += [f"> {w}" for w in mock_vlm_warnings(rep)]
    if figs:
        lines += ["", "## Hình", ""] + [f"![{f}]({f})" for f in figs]
    path = out / "ablation.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

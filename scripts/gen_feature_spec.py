"""Sinh src/medtrack/features/FEATURE_SPEC.md từ features/spec.py."""

from pathlib import Path

from medtrack.features.spec import render_markdown

OUT = Path(__file__).resolve().parents[1] / "src" / "medtrack" / "features" / "FEATURE_SPEC.md"

if __name__ == "__main__":
    OUT.write_text(render_markdown(), encoding="utf-8")
    print(f"Đã ghi {OUT}")

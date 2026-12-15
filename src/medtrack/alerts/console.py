"""Cảnh báo ra console (stderr)."""

from __future__ import annotations

import sys
from typing import TextIO


class ConsoleAlert:
    """In cảnh báo ra luồng văn bản (mặc định stderr)."""

    name = "console"

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream

    def send(self, text: str) -> None:
        print(f"[CẢNH BÁO] {text}", file=self.stream or sys.stderr, flush=True)

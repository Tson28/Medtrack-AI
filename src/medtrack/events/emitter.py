"""Dựng và ghi Event JSON cấp phiên (``SessionEvent``).

Mỗi sự kiện được kiểm schema (pydantic) trước khi ghi: ``<output_dir>/<session_id>.json`` và một
dòng trong ``<output_dir>/events.jsonl``. ``model_versions`` ghi phiên bản mã, git hash và dấu vân
tay (sha256 rút gọn) của từng tệp mô hình đã dùng, để tái lập.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

from medtrack import __version__
from medtrack.fsm.state_machine import FSMResult
from medtrack.fusion.decision_gate import GATE_OUTCOMES, GateDecision
from medtrack.fusion.keyframes import KeyFrame
from medtrack.runinfo import get_git_info
from medtrack.schemas import EvidenceItem, Outcome, SessionEvent


def file_fingerprint(path: str | Path | None) -> str:
    """sha256 rút gọn 12 ký tự của tệp; "none" nếu không dùng tệp."""
    if path is None:
        return "none"
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def model_versions(**files: str | Path | None) -> dict[str, str]:
    """Phiên bản mã + git + dấu vân tay các tệp mô hình (tên=đường dẫn hoặc None)."""
    g = get_git_info()
    out = {"medtrack": __version__, "git": str(g.get("hash") or "unknown")}
    out.update({name: file_fingerprint(p) for name, p in files.items()})
    return out


def build_event(
    session_id: str,
    start: datetime,
    duration_sec: float,
    decision: GateDecision,
    fsm: FSMResult,
    keyframes: list[KeyFrame],
    versions: dict[str, str],
) -> SessionEvent:
    """Event JSON của một phiên đã có kết luận."""
    evidence = [
        EvidenceItem(frame_idx=k.frame_idx, timestamp_sec=k.timestamp_sec, kind=k.kind)
        for k in keyframes
    ]
    evidence += [
        EvidenceItem(timestamp_sec=fsm.end_t, kind="order_flag", note=f.value)
        for f in fsm.order_flags
    ]
    evidence.append(
        EvidenceItem(timestamp_sec=max(0.0, fsm.end_t), kind="decision", note=decision.reason[:500])
    )
    return SessionEvent(
        session_id=session_id,
        timestamp_start=start,
        timestamp_end=start + timedelta(seconds=max(0.0, duration_sec)),
        outcome=decision.outcome,
        probabilities=decision.probabilities,
        difficulty_flags=decision.difficulty_flags,
        num_sips=fsm.num_sips,
        time_to_complete_sec=fsm.time_to_complete_sec,
        evidence=evidence,
        used_vlm=decision.used_vlm,
        needs_review=decision.needs_review,
        model_versions=versions,
    )


def missed_dose_event(
    session_id: str, window_start: datetime, window_end: datetime, window_name: str,
    versions: dict[str, str],
) -> SessionEvent:  # fmt: skip
    """Sự kiện MISSED do bộ lập lịch: hết cửa sổ uống thuốc mà không có phiên nào bắt đầu."""
    probs = {o: (1.0 if o == Outcome.MISSED else 0.0) for o in GATE_OUTCOMES}
    return SessionEvent(
        session_id=session_id,
        timestamp_start=window_start,
        timestamp_end=window_end,
        outcome=Outcome.MISSED,
        probabilities=probs,
        num_sips=0,
        evidence=[
            EvidenceItem(
                timestamp_sec=0.0,
                kind="schedule",
                note=f"hết cửa sổ '{window_name}' mà không thấy phiên uống thuốc nào bắt đầu",
            )
        ],
        model_versions=versions,
    )


class EventEmitter:
    """Ghi sự kiện ra thư mục (mỗi sự kiện một tệp + events.jsonl)."""

    def __init__(self, output_dir: str | Path) -> None:
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.emitted: list[SessionEvent] = []

    def emit(self, event: SessionEvent) -> Path:
        """Kiểm schema lại (phòng khi bị sửa sau khi dựng) rồi ghi; trả đường dẫn tệp JSON."""
        event = SessionEvent.model_validate(event.model_dump())
        text = event.model_dump_json(indent=2)
        path = self.dir / f"{event.session_id}.json"
        path.write_text(text, encoding="utf-8")
        with (self.dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(json.loads(text), ensure_ascii=False) + "\n")
        self.emitted.append(event)
        return path

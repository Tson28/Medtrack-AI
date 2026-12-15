"""Prompt và lược đồ JSON cho VLM.

VLM chỉ được gọi cho ca mơ hồ, nhận 4-8 khung then chốt (đã làm mờ mặt nếu bật) và phải trả về
ĐÚNG một đối tượng JSON theo ``VLMResult``. Prompt nhắc rõ: đây là ước lượng, không khẳng định.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from medtrack.schemas import DifficultyFlag, VLMResult

SYSTEM_PROMPT = (
    "You review a few still frames from a home video of one person taking a medication dose. "
    "Estimate what happened from visible evidence only; never claim certainty. "
    "Faces may be blurred for privacy. Reply with exactly one JSON object and nothing else."
)

#: Mô tả trường để đưa vào prompt (đồng bộ với VLMResult, có test kiểm tra).
FIELD_SPEC: dict[str, str] = {
    "pill_taken": "boolean: the pill appears to have been put into the mouth and not removed",
    "water_drunk": "boolean: the person appears to drink from a cup/straw/spoon after that",
    "difficulty_signs": "array of zero or more of: "
    + ", ".join(f'"{f.value}"' for f in DifficultyFlag),
    "confidence": "number 0-1: how confident this estimate is",
    "reason": "string, at most 200 characters, short justification",
}


def build_user_prompt(frame_notes: Sequence[str], context: str = "") -> str:
    """Prompt cho một lần gọi: mô tả từng khung (theo thứ tự ảnh) + định dạng JSON bắt buộc."""
    lines = ["Frames, in the same order as the images:"]
    lines += [f"{i + 1}. {note}" for i, note in enumerate(frame_notes)]
    if context:
        lines += ["", f"Context from the on-device pipeline (may be wrong): {context}"]
    lines += [
        "",
        "Return exactly one JSON object with these keys:",
        json.dumps(FIELD_SPEC, ensure_ascii=False, indent=1),
        "No markdown, no extra keys.",
    ]
    return "\n".join(lines)


def correction_prompt(error: str) -> str:
    """Thêm vào lần thử lại khi câu trả lời trước sai định dạng."""
    return (
        f"Your previous answer was rejected: {error[:300]}. "
        "Reply again with exactly one valid JSON object matching the required keys."
    )


def schema_keys() -> set[str]:
    """Các khóa của VLMResult (dùng trong test để giữ FIELD_SPEC đồng bộ)."""
    return set(VLMResult.model_fields)

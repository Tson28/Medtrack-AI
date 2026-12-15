"""Giao diện VLMBackend: mã hóa ảnh (làm mờ mặt), gọi mô hình, kiểm schema, thử lại, thống kê.

``verify`` gọi tối đa ``1 + max_retries`` lần. Mỗi lần câu trả lời không phải JSON hợp lệ theo
``VLMResult`` (hoặc lời gọi ném lỗi), lần sau gửi kèm lời nhắc sửa định dạng. Hết số lần thì trả
None: decision gate coi như không có p_vlm. Mọi lần gọi được ghi vào ``VLMStats`` (số lần gọi,
độ trễ, token, chi phí ước tính; chi phí là None khi cấu hình chưa điền giá).
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from pydantic import ValidationError

from medtrack.config import VLMConfig, VLMKeyframesConfig
from medtrack.schemas import VLMResult
from medtrack.vlm.prompts import SYSTEM_PROMPT, build_user_prompt, correction_prompt

log = logging.getLogger(__name__)

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 pixel


class VLMUnavailableError(RuntimeError):
    """Không thể tạo backend (thiếu thư viện hoặc biến môi trường)."""


class FaceUnknownError(ValueError):
    """Bật làm mờ mặt nhưng không biết vị trí mặt: khung không được gửi."""


@dataclass
class KeyframeImage:
    """Một khung gửi VLM: ảnh BGR (None khi chỉ có đặc trưng) và ghi chú.

    ``face_boxes``: hộp mặt từ MediaPipe; ``[]`` = đã dò và KHÔNG có mặt (gửi được nguyên trạng);
    ``None`` = không biết (chưa dò).
    """

    image: np.ndarray | None
    note: str
    face_boxes: list[Box] | None = None


@dataclass(frozen=True)
class RawResponse:
    """Câu trả lời thô của mô hình."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class VLMCallRecord:
    """Một lần ``verify`` (gồm mọi lần thử)."""

    ok: bool
    attempts: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    n_images: int
    errors: list[str] = field(default_factory=list)


@dataclass
class VLMStats:
    """Thống kê cộng dồn."""

    records: list[VLMCallRecord] = field(default_factory=list)

    def add(self, rec: VLMCallRecord) -> None:
        self.records.append(rec)

    def summary(self) -> dict[str, object]:
        lat = [r.latency_ms for r in self.records]
        costs = [r.cost_usd for r in self.records]
        return {
            "calls": len(self.records),
            "failures": sum(not r.ok for r in self.records),
            "attempts": sum(r.attempts for r in self.records),
            "latency_ms_mean": float(np.mean(lat)) if lat else None,
            "latency_ms_max": float(np.max(lat)) if lat else None,
            "input_tokens": sum(r.input_tokens for r in self.records),
            "output_tokens": sum(r.output_tokens for r in self.records),
            "cost_usd": None if any(c is None for c in costs) else float(sum(costs)),  # type: ignore[arg-type]
        }


# --------------------------------------------------------------------------- ảnh


def blur_regions(image: np.ndarray, boxes: list[Box], margin: float = 0.25) -> np.ndarray:
    """Làm mờ mạnh (Gaussian) các vùng hộp, nới rộng mỗi phía ``margin`` kích thước hộp."""
    import cv2

    out = image.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        a = int(max(0, x1 - margin * bw))
        b = int(max(0, y1 - margin * bh))
        c = int(min(w, x2 + margin * bw))
        d = int(min(h, y2 + margin * bh))
        if c > a and d > b:
            k = max(31, ((max(c - a, d - b) // 2) | 1))
            out[b:d, a:c] = cv2.GaussianBlur(out[b:d, a:c], (k, k), 0)
    return out


def detect_faces_haar(image: np.ndarray) -> list[Box] | None:
    """Dự phòng khi không có hộp mặt từ MediaPipe: Haar cascade của OpenCV.

    Trả None nếu bản OpenCV không có Haar (OpenCV 5 đã bỏ ``CascadeClassifier``) hoặc thiếu tệp.
    """
    import cv2

    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if det.empty():
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    return [(float(x), float(y), float(x + fw), float(y + fh)) for x, y, fw, fh in faces]


def encode_image(img: KeyframeImage, kcfg: VLMKeyframesConfig, blur_faces: bool) -> bytes:
    """Thu nhỏ (cạnh dài <= image_max_side), làm mờ mặt nếu bật, mã hóa JPEG.

    Bật làm mờ mà không biết vị trí mặt (không có hộp từ MediaPipe, không dò được bằng Haar) thì
    ném ``FaceUnknownError``: thà không gửi khung đó còn hơn gửi mặt không làm mờ.
    """
    import cv2

    if img.image is None:
        raise ValueError("Không có ảnh để mã hóa")
    im = img.image
    if blur_faces:
        boxes = img.face_boxes if img.face_boxes is not None else detect_faces_haar(im)
        if boxes is None:
            raise FaceUnknownError("không biết vị trí mặt")
        im = blur_regions(im, boxes)
    h, w = im.shape[:2]
    scale = kcfg.image_max_side / max(h, w)
    if scale < 1.0:
        im = cv2.resize(im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, kcfg.jpeg_quality])
    if not ok:
        raise ValueError("Mã hóa JPEG thất bại")
    return buf.tobytes()


# --------------------------------------------------------------------------- JSON


def parse_vlm_json(text: str) -> VLMResult:
    """Lấy đối tượng JSON trong câu trả lời và kiểm theo ``VLMResult`` (ném ValueError nếu sai)."""
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("không tìm thấy đối tượng JSON")
    try:
        data = json.loads(text[a : b + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON không hợp lệ: {exc}") from exc
    try:
        return VLMResult.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"sai lược đồ: {exc.errors()[:3]}") from exc


# --------------------------------------------------------------------------- backend


class VLMBackend(ABC):
    """Lớp cơ sở: lớp con chỉ cài ``_complete``."""

    name = "base"

    def __init__(self, cfg: VLMConfig) -> None:
        self.cfg = cfg
        self.stats = VLMStats()

    @abstractmethod
    def _complete(self, images: list[bytes], system: str, prompt: str) -> RawResponse:
        """Một lời gọi mô hình."""

    def _cost(self, tin: int, tout: int) -> float | None:
        if self.cfg.price_per_mtok_input is None or self.cfg.price_per_mtok_output is None:
            return None
        return (tin * self.cfg.price_per_mtok_input + tout * self.cfg.price_per_mtok_output) / 1e6

    def verify(self, frames: list[KeyframeImage], context: str = "") -> VLMResult | None:
        """Gọi VLM với các khung then chốt; trả VLMResult hợp lệ hoặc None nếu thất bại."""
        images: list[bytes] = []
        notes: list[str] = []
        skipped = 0
        for f in frames:
            if f.image is None:
                continue
            try:
                images.append(encode_image(f, self.cfg.keyframes, self.cfg.blur_faces))
                notes.append(f.note)
            except FaceUnknownError:
                skipped += 1
        errors: list[str] = []
        if skipped:
            errors.append(f"bỏ {skipped} khung vì không biết vị trí mặt để làm mờ")
        if skipped and not images:  # có ảnh nhưng không gửi được khung nào an toàn
            self.stats.add(VLMCallRecord(False, 0, 0.0, 0, 0, self._cost(0, 0), 0, errors))
            log.warning("Không gọi VLM: không còn khung nào gửi được an toàn")
            return None
        base_prompt = build_user_prompt(notes or [f.note for f in frames], context)
        prompt = base_prompt
        tin = tout = 0
        t0 = time.perf_counter()
        result: VLMResult | None = None
        attempts = 0
        for _ in range(1 + self.cfg.max_retries):
            attempts += 1
            try:
                raw = self._complete(images, SYSTEM_PROMPT, prompt)
            except Exception as exc:  # lỗi mạng/API: tính là một lần thử thất bại
                errors.append(f"lỗi gọi: {type(exc).__name__}: {exc}")
                continue
            tin += raw.input_tokens
            tout += raw.output_tokens
            try:
                result = parse_vlm_json(raw.text)
                break
            except ValueError as exc:
                errors.append(str(exc))
                prompt = base_prompt + "\n\n" + correction_prompt(str(exc))
        rec = VLMCallRecord(
            ok=result is not None,
            attempts=attempts,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=tin,
            output_tokens=tout,
            cost_usd=self._cost(tin, tout),
            n_images=len(images),
            errors=errors,
        )
        self.stats.add(rec)
        if result is None:
            log.warning("VLM thất bại sau %d lần: %s", attempts, errors[-1] if errors else "")
        return result

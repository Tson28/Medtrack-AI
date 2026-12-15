"""VLM (schema, thử lại, thống kê, làm mờ mặt, Anthropic giả), Event JSON, cảnh báo, lịch uống thuốc."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from medtrack.alerts import AlertDispatcher, RateLimiter, format_alert
from medtrack.alerts.console import ConsoleAlert
from medtrack.alerts.telegram import TelegramAlert
from medtrack.config import AlertsConfig, AppConfig, DoseWindow, ScheduleConfig, VLMConfig
from medtrack.events.emitter import EventEmitter, build_event, missed_dose_event, model_versions
from medtrack.fsm.state_machine import FSMResult
from medtrack.fusion.decision_gate import DecisionGate, GateInputs
from medtrack.fusion.keyframes import KeyFrame
from medtrack.schedule.scheduler import DoseScheduler
from medtrack.schemas import FSMState, Outcome, SessionEvent, VLMResult
from medtrack.vlm import VLMUnavailableError, build_backend
from medtrack.vlm.anthropic_backend import AnthropicBackend
from medtrack.vlm.base import KeyframeImage, blur_regions, encode_image, parse_vlm_json
from medtrack.vlm.mock_backend import MockBackend
from medtrack.vlm.prompts import FIELD_SPEC, build_user_prompt, schema_keys

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
GOOD = '{"pill_taken": true, "water_drunk": false, "difficulty_signs": ["cough"], "confidence": 0.6, "reason": "ok"}'  # noqa: E501


def frames(n: int = 4, img: bool = True) -> list[KeyframeImage]:
    im = np.full((480, 640, 3), 128, np.uint8) if img else None
    return [KeyframeImage(im, f"frame {i}", [(200.0, 100.0, 300.0, 220.0)]) for i in range(n)]


# --------------------------------------------------------------------------- JSON + prompt


def test_prompt_lists_every_schema_field() -> None:
    assert set(FIELD_SPEC) == schema_keys()
    p = build_user_prompt(["a", "b"], context="ctx")
    assert "1. a" in p and "2. b" in p and "ctx" in p and '"pill_taken"' in p


def test_parse_vlm_json() -> None:
    r = parse_vlm_json("Đây là kết quả:\n" + GOOD + "\nxong")
    assert r.pill_taken and not r.water_drunk and r.confidence == 0.6
    with pytest.raises(ValueError, match="không tìm thấy"):
        parse_vlm_json("không có json")
    with pytest.raises(ValueError, match="JSON"):
        parse_vlm_json("{pill_taken: yes}")
    with pytest.raises(ValueError, match="lược đồ"):
        parse_vlm_json(GOOD.replace("0.6", "1.6"))
    with pytest.raises(ValueError, match="lược đồ"):
        parse_vlm_json(GOOD.replace('"cough"', '"sneeze"'))


# --------------------------------------------------------------------------- mock + thử lại


def test_mock_fixed_and_stats(cfg: AppConfig) -> None:
    m = MockBackend(cfg.vlm)
    r = m.verify(frames())
    assert isinstance(r, VLMResult) and r.reason.startswith("MOCK")
    assert m.last_n_images == 4
    s = m.stats.summary()
    assert s["calls"] == 1 and s["attempts"] == 1 and s["failures"] == 0
    assert s["cost_usd"] is None  # chưa điền giá: không bịa chi phí


def test_retry_until_valid(cfg: AppConfig) -> None:
    m = MockBackend(cfg.vlm, fail_first=2)  # max_retries = 2 -> lần thứ 3 hợp lệ
    assert m.verify(frames()) is not None
    rec = m.stats.records[-1]
    assert rec.ok and rec.attempts == 3 and len(rec.errors) == 2
    assert "rejected" in m.last_prompt  # lần thử lại có nhắc sửa định dạng


def test_gives_up_after_max_retries(cfg: AppConfig) -> None:
    m = MockBackend(cfg.vlm, fail_first=3)
    assert m.verify(frames()) is None
    assert m.n_calls == 3 and m.stats.summary()["failures"] == 1


def test_network_error_counts_as_attempt(cfg: AppConfig) -> None:
    m = MockBackend(cfg.vlm, raise_first=1)
    assert m.verify(frames()) is not None
    assert "ConnectionError" in m.stats.records[-1].errors[0]


def test_random_mock_is_seeded(cfg: AppConfig) -> None:
    a = [MockBackend(cfg.vlm, mode="random").verify(frames(1)) for _ in range(1)]
    b = [MockBackend(cfg.vlm, mode="random").verify(frames(1)) for _ in range(1)]
    assert a == b


def test_cost_estimate_when_prices_set(cfg: AppConfig) -> None:
    c = cfg.vlm.model_copy(update={"price_per_mtok_input": 3.0, "price_per_mtok_output": 15.0})
    m = MockBackend(c)
    m.verify(frames())
    rec = m.stats.records[-1]
    assert rec.cost_usd == pytest.approx((rec.input_tokens * 3 + rec.output_tokens * 15) / 1e6)


def test_frames_without_images(cfg: AppConfig) -> None:
    m = MockBackend(cfg.vlm)
    assert m.verify(frames(3, img=False)) is not None and m.last_n_images == 0


# --------------------------------------------------------------------------- ảnh


def test_blur_only_inside_box() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    out = blur_regions(img, [(80.0, 80.0, 120.0, 120.0)], margin=0.0)
    assert not np.array_equal(out[80:120, 80:120], img[80:120, 80:120])
    assert np.array_equal(out[:70], img[:70]) and np.array_equal(out[130:], img[130:])


def test_encode_image_resizes_and_blurs(cfg: AppConfig) -> None:
    import cv2

    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    kf = KeyframeImage(im, "x", [(800.0, 300.0, 1100.0, 700.0)])
    data = encode_image(kf, cfg.vlm.keyframes, blur_faces=True)
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert max(dec.shape[:2]) == cfg.vlm.keyframes.image_max_side
    face = dec[int(300 * 0.4) : int(700 * 0.4), int(800 * 0.4) : int(1100 * 0.4)]
    assert face.std() < 20  # vùng mặt đã bị làm mờ (ảnh gốc là nhiễu, std ~74)
    with pytest.raises(ValueError):
        encode_image(KeyframeImage(None, "x"), cfg.vlm.keyframes, True)


# --------------------------------------------------------------------------- Anthropic (client giả)


class FakeMessages:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict] = []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=1200, output_tokens=60),
        )


def test_anthropic_request_shape(cfg: AppConfig) -> None:
    fake = SimpleNamespace(messages=FakeMessages(GOOD))
    b = AnthropicBackend(cfg.vlm, client=fake)
    r = b.verify(frames(2))
    assert r is not None and r.difficulty_signs[0].value == "cough"
    kw = fake.messages.calls[0]
    assert kw["model"] == cfg.vlm.model and kw["max_tokens"] == cfg.vlm.max_tokens
    assert "temperature" not in kw  # SDK hiện tại không có tham số này
    content = kw["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]
    assert content[0]["source"]["media_type"] == "image/jpeg"
    assert b.stats.records[-1].input_tokens == 1200


def test_anthropic_requires_enabled_and_env(cfg: AppConfig, monkeypatch) -> None:
    monkeypatch.delenv(cfg.vlm.api_key_env, raising=False)
    with pytest.raises(VLMUnavailableError, match="tắt"):
        AnthropicBackend(cfg.vlm)
    on = cfg.vlm.model_copy(update={"enabled": True, "backend": "anthropic"})
    with pytest.raises(VLMUnavailableError, match=cfg.vlm.api_key_env):
        AnthropicBackend(on)
    with pytest.raises(VLMUnavailableError):
        build_backend(on)


def test_build_backend(cfg: AppConfig) -> None:
    assert build_backend(cfg.vlm) is None  # tắt mặc định
    assert isinstance(build_backend(cfg.vlm, mock=True), MockBackend)
    on = cfg.vlm.model_copy(update={"enabled": True, "backend": "mock"})
    assert isinstance(build_backend(on), MockBackend)


def test_config_never_holds_api_key() -> None:
    assert "api_key" not in VLMConfig.model_fields


# --------------------------------------------------------------------------- Event JSON


def _fsm() -> FSMResult:
    return FSMResult(
        outcome=Outcome.TAKEN, ended_by="mouth_check", end_t=12.0, final_state=FSMState.VERIFIED,
        transitions=[], timeouts=[], difficulty_flags=[], order_flags=[], num_sips=2,
        num_mouth_approaches=1, num_coughs=0, verified_by_mouth_check=True,
        time_to_complete_sec=9.5, reason="ok",
    )  # fmt: skip


def test_build_and_emit_event(cfg: AppConfig, tmp_path) -> None:
    d = DecisionGate(cfg).decide(GateInputs(_fsm(), None, 0.0))
    start = datetime(2026, 12, 11, 8, 5, tzinfo=TZ)
    ev = build_event(
        "s1", start, 12.0, d, _fsm(), [KeyFrame(10, 0.5, "pill_leaves_hand")],
        model_versions(tcn=None),
    )  # fmt: skip
    assert ev.timestamp_end == start + timedelta(seconds=12)
    assert ev.num_sips == 2 and ev.time_to_complete_sec == 9.5 and not ev.used_vlm
    assert ev.model_versions["tcn"] == "none" and "git" in ev.model_versions
    assert [e.kind for e in ev.evidence] == ["pill_leaves_hand", "decision"]
    em = EventEmitter(tmp_path / "ev")
    path = em.emit(ev)
    back = SessionEvent.model_validate_json(path.read_text(encoding="utf-8"))
    assert back == ev
    em.emit(ev.model_copy(update={"session_id": "s2"}))
    lines = (tmp_path / "ev" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["session_id"] for x in lines] == ["s1", "s2"]
    assert "ước lượng" in ev.describe()


def test_missed_dose_event() -> None:
    s = datetime(2026, 12, 11, 7, 30, tzinfo=TZ)
    ev = missed_dose_event("d_missed", s, s + timedelta(hours=1), "sang", {"x": "y"})
    assert ev.outcome == Outcome.MISSED and ev.probabilities[Outcome.MISSED] == 1.0
    assert ev.evidence[0].kind == "schedule"


def test_model_version_fingerprint(tmp_path) -> None:
    f = tmp_path / "m.bin"
    f.write_bytes(b"abc")
    v = model_versions(m=f)
    assert len(v["m"]) == 12 and v["medtrack"]


# --------------------------------------------------------------------------- cảnh báo


def test_rate_limiter() -> None:
    rl = RateLimiter(min_interval_sec=60, max_per_hour=3)
    assert rl.allow(0) and not rl.allow(30) and rl.allow(60) and rl.allow(120)
    assert not rl.allow(1000)  # đã 3 lần trong 1 giờ
    assert rl.allow(3601)  # lần đầu (t=0) rời cửa sổ trượt


def _event(outcome: Outcome, sid: str = "s") -> SessionEvent:
    t = datetime(2026, 12, 11, 8, 0, tzinfo=TZ)
    return SessionEvent(
        session_id=sid, timestamp_start=t, timestamp_end=t, outcome=outcome,
        probabilities={Outcome.TAKEN: 1.0}, num_sips=0,
        needs_review=outcome == Outcome.NEEDS_REVIEW,
    )  # fmt: skip


class Sink:
    name = "fake"

    def __init__(self, fail: bool = False) -> None:
        self.msgs: list[str] = []
        self.fail = fail

    def send(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("down")
        self.msgs.append(text)


def test_dispatcher_filters_and_limits() -> None:
    now = [datetime(2026, 12, 11, 8, 0, tzinfo=UTC)]
    ok, broken = Sink(), Sink(fail=True)
    d = AlertDispatcher(AlertsConfig(min_interval_sec=300, max_per_hour=6), [broken, ok],
                        clock=lambda: now[0])  # fmt: skip
    assert not d.dispatch(_event(Outcome.TAKEN))  # không thuộc alert_outcomes
    assert d.dispatch(_event(Outcome.MISSED))
    assert not d.dispatch(_event(Outcome.NEEDS_REVIEW))  # quá gần lần trước
    now[0] += timedelta(minutes=6)
    assert d.dispatch(_event(Outcome.NEEDS_REVIEW))
    assert d.sent == 2 and d.suppressed == 1
    assert len(ok.msgs) == 2 and "ước lượng" in ok.msgs[0] and "không phải chẩn đoán" in ok.msgs[0]
    assert len(d.errors) == 2  # kênh lỗi không chặn kênh còn lại


def test_console_alert() -> None:
    buf = io.StringIO()
    ConsoleAlert(buf).send(format_alert(_event(Outcome.MISSED)))
    assert "[CẢNH BÁO]" in buf.getvalue() and "bỏ lỡ" in buf.getvalue()


def test_telegram_alert(monkeypatch) -> None:
    sent = []

    def post(url: str, body: bytes, timeout: float) -> int:
        sent.append((url, json.loads(body)))
        return 200

    cfg = AlertsConfig(telegram_enabled=True)
    monkeypatch.setenv(cfg.telegram_token_env, "SECRET123")
    monkeypatch.setenv(cfg.telegram_chat_id_env, "42")
    t = TelegramAlert.from_env(cfg, post=post)
    t.send("xin chào")
    assert sent == [("https://api.telegram.org/botSECRET123/sendMessage",
                     {"chat_id": "42", "text": "xin chào"})]  # fmt: skip
    assert "SECRET" not in repr(t)
    with pytest.raises(RuntimeError):
        TelegramAlert("a", "b", post=lambda u, b, t: 500).send("x")
    monkeypatch.delenv(cfg.telegram_token_env)
    with pytest.raises(ValueError):
        TelegramAlert.from_env(cfg)


# --------------------------------------------------------------------------- lịch


def sched(windows=None, start=datetime(2026, 12, 11, 6, 0, tzinfo=TZ)) -> DoseScheduler:
    c = ScheduleConfig(windows=windows or [DoseWindow(name="sang", time="08:00", tolerance_min=30)])
    return DoseScheduler(c, start)


def test_missed_when_window_ends_without_session() -> None:
    s = sched()
    assert s.tick(datetime(2026, 12, 11, 8, 29, tzinfo=TZ)) == []
    due = s.tick(datetime(2026, 12, 11, 8, 31, tzinfo=TZ))
    assert [d.name for d in due] == ["sang"] and due[0].key == "2026-12-11_sang"
    assert s.tick(datetime(2026, 12, 11, 9, 0, tzinfo=TZ)) == []  # chỉ báo một lần


def test_no_missed_when_session_started_in_window() -> None:
    s = sched()
    assert s.session_started(datetime(2026, 12, 11, 8, 10, tzinfo=TZ)).name == "sang"
    assert s.tick(datetime(2026, 12, 11, 8, 45, tzinfo=TZ)) == []


def test_session_outside_window_does_not_count() -> None:
    s = sched()
    assert s.session_started(datetime(2026, 12, 11, 7, 0, tzinfo=TZ)) is None
    assert len(s.tick(datetime(2026, 12, 11, 8, 31, tzinfo=TZ))) == 1


def test_window_before_start_is_ignored() -> None:
    s = sched(start=datetime(2026, 12, 11, 9, 0, tzinfo=TZ))
    assert s.tick(datetime(2026, 12, 11, 9, 1, tzinfo=TZ)) == []
    assert len(s.tick(datetime(2026, 12, 12, 8, 31, tzinfo=TZ))) == 1  # hôm sau vẫn báo


def test_window_across_midnight_and_timezone() -> None:
    s = sched([DoseWindow(name="dem", time="23:50", tolerance_min=30)])
    assert s.active_slot(datetime(2026, 12, 12, 0, 10, tzinfo=TZ)).day.isoformat() == "2026-12-11"
    # 00:21 giờ VN = 17:21 UTC hôm trước
    due = s.tick(datetime(2026, 12, 11, 17, 21, tzinfo=UTC))
    assert [d.key for d in due] == ["2026-12-11_dem"]
    with pytest.raises(ValueError):
        s.tick(datetime(2026, 12, 12, 1, 0))
    with pytest.raises(ValueError):
        DoseScheduler(ScheduleConfig(), datetime(2026, 1, 1))


def test_unknown_face_frames_are_not_sent(cfg: AppConfig, monkeypatch) -> None:
    """Bật làm mờ mà không biết mặt ở đâu: không gửi khung đó (không gọi VLM nếu không còn khung)."""
    import medtrack.vlm.base as base

    monkeypatch.setattr(base, "detect_faces_haar", lambda im: None)  # như OpenCV 5 (không có Haar)
    m = MockBackend(cfg.vlm)
    unknown = [KeyframeImage(np.zeros((100, 100, 3), np.uint8), "x", None) for _ in range(3)]
    assert m.verify(unknown) is None and m.n_calls == 0
    assert "vị trí mặt" in m.stats.records[-1].errors[0]
    no_face = [KeyframeImage(np.zeros((100, 100, 3), np.uint8), "y", [])]  # đã dò: không có mặt
    assert m.verify(unknown + no_face) is not None and m.last_n_images == 1
    off = MockBackend(cfg.vlm.model_copy(update={"blur_faces": False}))
    assert off.verify(unknown) is not None and off.last_n_images == 3

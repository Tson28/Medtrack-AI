"""Xuất TCN và YOLO26 sang ONNX, kiểm tra kết quả khớp, đo tốc độ trên CPU (và GPU nếu có).

TCN: ``torch.onnx.export`` (bộ xuất mới dựa trên torch.export, cần ``onnxscript``; thiếu thì dùng
bộ xuất TorchScript cũ), trục batch động. Kiểm tra: chênh lệch tuyệt đối lớn nhất giữa PyTorch
và onnxruntime trên các cửa sổ ngẫu nhiên.

YOLO26: ``YOLO(weights).export(format="onnx", imgsz=...)`` của Ultralytics (cần tệp trọng số;
môi trường không có mạng sẽ không tải được ``yolo26n.pt``).

Tốc độ: độ trễ một lần suy luận (batch 1) và thông lượng, trung vị trên ``repeats`` lần sau
``warmup`` lần khởi động. GPU chỉ đo khi có CUDA (torch) / CUDAExecutionProvider (onnxruntime).
Số đo phụ thuộc máy: chỉ ghi lại, không phải chỉ số của mô hình.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.features.spec import NUM_INPUT_DIMS


def _bench(fn: Callable[[], Any], warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    return {"latency_ms_median": med, "latency_ms_p95": float(np.percentile(ts, 95)),
            "runs_per_sec": 1000.0 / med if med > 0 else 0.0}  # fmt: skip


def export_tcn(
    checkpoint: str | Path,
    out_path: str | Path,
    warmup: int = 5,
    repeats: int = 50,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Xuất TCN, kiểm tra khớp với PyTorch, đo tốc độ. Trả từ điển báo cáo."""
    import torch

    from medtrack.models.tcn import load_checkpoint

    model, _, meta = load_checkpoint(str(checkpoint))
    size = int(meta.get("window", {}).get("size_frames", 50))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(2, size, NUM_INPUT_DIMS)
    exporter = "dynamo"
    try:
        torch.onnx.export(
            model, (dummy,), str(out), input_names=["windows"], output_names=["logits"],
            dynamic_shapes={"x": {0: torch.export.Dim("batch")}}, dynamo=True,
        )  # fmt: skip
    except Exception as exc:  # thiếu onnxscript hoặc bộ xuất mới lỗi -> bộ xuất cũ
        log(f"Bộ xuất ONNX mới lỗi ({type(exc).__name__}); dùng bộ xuất TorchScript")
        exporter = "torchscript"
        torch.onnx.export(
            model, (dummy,), str(out), input_names=["windows"], output_names=["logits"],
            dynamic_axes={"windows": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False,
        )  # fmt: skip

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, size, NUM_INPUT_DIMS)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = sess.run(None, {in_name: x})[0]
    max_diff = float(np.abs(ref - got).max())
    x1 = x[:1]
    t1 = torch.from_numpy(x1)
    speed: dict[str, Any] = {}
    with torch.no_grad():
        speed["torch_cpu"] = _bench(lambda: model(t1), warmup, repeats)
    speed["onnxruntime_cpu"] = _bench(lambda: sess.run(None, {in_name: x1}), warmup, repeats)
    if torch.cuda.is_available():
        mg = model.to("cuda")
        tg = t1.to("cuda")

        def run_gpu() -> None:
            with torch.no_grad():
                mg(tg)
            torch.cuda.synchronize()

        speed["torch_cuda"] = _bench(run_gpu, warmup, repeats)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        sg = ort.InferenceSession(str(out), providers=["CUDAExecutionProvider"])
        speed["onnxruntime_cuda"] = _bench(lambda: sg.run(None, {in_name: x1}), warmup, repeats)
    return {
        "model": "tcn", "onnx": str(out), "exporter": exporter, "window_frames": size,
        "max_abs_diff_vs_torch": max_diff, "matches": max_diff < 1e-3, "speed_batch1": speed,
    }  # fmt: skip


def export_yolo(
    weights: str | Path,
    imgsz: int,
    warmup: int = 3,
    repeats: int = 20,
    yolo_cls: Any = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Xuất YOLO bằng Ultralytics rồi đo tốc độ ONNX trên ảnh ngẫu nhiên kích thước ``imgsz``."""
    if yolo_cls is None:
        from ultralytics import YOLO as yolo_cls  # noqa: N811

    path = Path(str(yolo_cls(str(weights)).export(format="onnx", imgsz=imgsz)))
    import onnxruntime as ort

    speed: dict[str, Any] = {}
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", *providers]
    for prov in providers:
        sess = ort.InferenceSession(str(path), providers=[prov])
        inp = sess.get_inputs()[0]
        shape = [1 if not isinstance(d, int) else d for d in inp.shape]
        if len(shape) == 4:
            shape[2] = shape[2] if isinstance(inp.shape[2], int) else imgsz
            shape[3] = shape[3] if isinstance(inp.shape[3], int) else imgsz
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        key = "onnxruntime_cuda" if prov.startswith("CUDA") else "onnxruntime_cpu"
        speed[key] = _bench(lambda s=sess, n=inp.name, v=x: s.run(None, {n: v}), warmup, repeats)
    return {"model": "yolo", "onnx": str(path), "imgsz": imgsz, "speed_batch1": speed}


def write_export_report(results: list[dict[str, Any]], out_dir: str | Path) -> Path:
    """Ghi export_report.json kèm thông tin máy (vì tốc độ phụ thuộc phần cứng)."""
    import onnxruntime as ort

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    path = Path(out_dir) / "export_report.json"
    path.write_text(json.dumps({"machine": info, "models": results}, indent=2, ensure_ascii=False),
                    encoding="utf-8")  # fmt: skip
    return path

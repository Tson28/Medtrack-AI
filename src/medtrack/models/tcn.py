"""TCN nhân quả giãn nhận dạng hành động (8 lớp) + chuẩn hóa đặc trưng + augmentation.

Kiến trúc: ``n_blocks`` khối dư; mỗi khối gồm 2 lớp Conv1d NHÂN QUẢ (đệm bên trái
``(k-1)·d``, không nhìn khung tương lai) với GroupNorm theo từng bước thời gian, ReLU, Dropout;
nối tắt 1x1 khi đổi số kênh.
Đầu ra của cửa sổ = logits tại BƯỚC CUỐI (vùng tiếp nhận 1 + 2(k-1)·Σd = 61 khung với mặc định,
phủ trọn cửa sổ 50 khung). Nhờ vậy cùng một mô hình chạy được theo luồng.

Chuẩn hóa: z-score từng đặc trưng, thống kê chỉ trên các giá trị QUAN SÁT ĐƯỢC của tập train.
Giá trị không quan sát được (mask nhóm = 0, hoặc đặc trưng cần tham chiếu mặt khi face_ok = 0)
được đặt 0 sau chuẩn hóa; mô hình phân biệt được nhờ các cột mask giữ nguyên.

Augmentation (trên đặc trưng THÔ, trước chuẩn hóa, giữ bất biến mask): co giãn thời gian (lân cận
gần nhất, giữ khung cuối), lật trái/phải (FLIP_SIGN), tắt ngẫu nhiên một nhóm trên một đoạn;
nhiễu Gauss thêm SAU chuẩn hóa chỉ vào giá trị quan sát được.

Mô-đun này cần torch (nhóm ``ml``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from medtrack.config import TCNAugmentConfig, TCNConfig
from medtrack.features.spec import (
    FLIP_SIGN,
    GROUP_SLICES,
    GROUPS,
    MOUTH_REF_IDX,
    NUM_FEATURES,
    NUM_INPUT_DIMS,
)
from medtrack.features.windowing import window_probs_to_frames  # noqa: F401 (tái xuất)

_FACE_COL = NUM_FEATURES + GROUPS.index("face")


def receptive_field(kernel_size: int, dilations: list[int]) -> int:
    """Số khung đầu vào ảnh hưởng tới một bước đầu ra (2 conv mỗi khối)."""
    return 1 + 2 * (kernel_size - 1) * sum(dilations)


# --------------------------------------------------------------------------- kiến trúc


class CausalConv1d(nn.Conv1d):
    """Conv1d chỉ nhìn quá khứ: đệm trái (k-1)·d, không đệm phải."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__(c_in, c_out, kernel_size, dilation=dilation, padding=0)
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        return super().forward(nn.functional.pad(x, (self.left_pad, 0)))


class StepGroupNorm(nn.Module):
    """GroupNorm tính RIÊNG từng bước thời gian (chỉ trên kênh).

    ``nn.GroupNorm`` trên (B, C, T) lấy thống kê trên cả trục thời gian, tức là khung tương lai
    trong cửa sổ ảnh hưởng tới bước hiện tại: phá tính nhân quả (test phát hiện). Lớp này áp
    GroupNorm lên từng vectơ kênh (B·T, C).
    """

    def __init__(self, groups: int, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        b, c, t = x.shape
        y = self.norm(x.transpose(1, 2).reshape(b * t, c))
        return y.reshape(b, t, c).transpose(1, 2)


class TemporalBlock(nn.Module):
    """Khối dư: [CausalConv -> GroupNorm -> ReLU -> Dropout] x 2 + nối tắt."""

    def __init__(
        self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float, groups: int
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(c_in, c_out, kernel_size, dilation),
            StepGroupNorm(groups, c_out),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(c_out, c_out, kernel_size, dilation),
            StepGroupNorm(groups, c_out),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class TCN(nn.Module):
    """TCN nhân quả: (B, T, NUM_INPUT_DIMS) -> logits (B, num_classes) tại bước cuối."""

    def __init__(self, cfg: TCNConfig, in_dims: int = NUM_INPUT_DIMS) -> None:
        super().__init__()
        layers = []
        c_in = in_dims
        for d in cfg.dilations:
            layers.append(
                TemporalBlock(c_in, cfg.channels, cfg.kernel_size, d, cfg.dropout, cfg.norm_groups)
            )
            c_in = cfg.channels
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(cfg.channels, cfg.num_classes)
        self.in_dims = in_dims
        self.receptive_field = receptive_field(cfg.kernel_size, cfg.dilations)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ở MỌI bước (B, T, C); bước t chỉ phụ thuộc khung <= t."""
        if x.ndim != 3 or x.shape[2] != self.in_dims:
            raise ValueError(f"x phải có dạng (B, T, {self.in_dims})")
        h = self.blocks(x.transpose(1, 2))  # (B, ch, T)
        return self.head(h.transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_sequence(x)[:, -1, :]


# --------------------------------------------------------------------------- chuẩn hóa


def observed_mask(x: np.ndarray) -> np.ndarray:
    """(…, NUM_FEATURES) bool: giá trị đặc trưng có quan sát được hay không."""
    feats_shape = x.shape[:-1] + (NUM_FEATURES,)
    obs = np.zeros(feats_shape, dtype=bool)
    for gi, g in enumerate(GROUPS):
        obs[..., GROUP_SLICES[g]] = (x[..., NUM_FEATURES + gi] > 0.5)[..., None]
    face_missing = x[..., _FACE_COL] <= 0.5
    obs[..., MOUTH_REF_IDX] &= ~face_missing[..., None]
    return obs


@dataclass
class FeatureNormalizer:
    """z-score từng đặc trưng; giá trị không quan sát được -> 0."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, min_std: float = 1e-3) -> FeatureNormalizer:
        """Thống kê trên ``x`` (N, T, NUM_INPUT_DIMS), chỉ các giá trị quan sát được."""
        flat = x.reshape(-1, x.shape[-1])
        obs = observed_mask(flat)
        feats = flat[:, :NUM_FEATURES].astype(np.float64)
        mean = np.zeros(NUM_FEATURES)
        std = np.ones(NUM_FEATURES)
        for j in range(NUM_FEATURES):
            v = feats[obs[:, j], j]
            if v.size:
                mean[j] = v.mean()
                std[j] = max(float(v.std()), min_std)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Trả bản chuẩn hóa float32 cùng hình dạng; cột mask giữ nguyên."""
        out = np.array(x, dtype=np.float32, copy=True)
        obs = observed_mask(out)
        z = (out[..., :NUM_FEATURES] - self.mean) / self.std
        out[..., :NUM_FEATURES] = np.where(obs, z, 0.0)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureNormalizer:
        return cls(mean=np.asarray(d["mean"], dtype=np.float64), std=np.asarray(d["std"]))


# --------------------------------------------------------------------------- augmentation


def _zero_group(win: np.ndarray, group: str, a: int, b: int) -> None:
    gi = GROUPS.index(group)
    win[a:b, GROUP_SLICES[group]] = 0.0
    win[a:b, NUM_FEATURES + gi] = 0.0
    if group == "face":  # mất mặt -> mất tham chiếu miệng (FEATURE_SPEC mục 4)
        win[a:b, MOUTH_REF_IDX] = 0.0


def augment_window(win: np.ndarray, aug: TCNAugmentConfig, rng: np.random.Generator) -> np.ndarray:
    """Augment một cửa sổ thô (T, NUM_INPUT_DIMS); giữ bất biến ``mask = 0 ⇒ đặc trưng = 0``."""
    out = np.array(win, dtype=np.float32, copy=True)
    t = out.shape[0]
    if aug.time_warp_max > 0:
        f = rng.uniform(1.0 - aug.time_warp_max, 1.0 + aug.time_warp_max)
        idx = (t - 1) - np.round((t - 1 - np.arange(t)) * f).astype(np.int64)
        out = out[np.clip(idx, 0, t - 1)]
    if rng.random() < aug.flip_prob:
        out[:, :NUM_FEATURES] *= FLIP_SIGN
    for g in GROUPS:
        if rng.random() < aug.group_dropout_prob:
            length = int(rng.integers(max(1, t // 5), max(2, t // 2) + 1))
            a = int(rng.integers(0, t - length + 1))
            _zero_group(out, g, a, a + length)
    return out


def add_noise(xn: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    """Nhiễu Gauss (đơn vị z-score) chỉ trên các giá trị quan sát được."""
    if std <= 0:
        return xn
    out = xn.copy()
    obs = observed_mask(out)
    noise = rng.normal(0.0, std, size=obs.shape).astype(np.float32)
    out[..., :NUM_FEATURES] += np.where(obs, noise, 0.0)
    return out


# --------------------------------------------------------------------------- loss


def class_weights(y: np.ndarray, n_classes: int, mode: str) -> np.ndarray:
    """Trọng số lớp: ``inverse_freq`` = N / (C_có_mẫu · n_c); lớp không có mẫu -> 0."""
    if mode == "none":
        return np.ones(n_classes, dtype=np.float32)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return w.astype(np.float32)


class FocalLoss(nn.Module):
    """Focal loss đa lớp có trọng số lớp (alpha)."""

    def __init__(self, gamma: float, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, dim=-1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum().clamp_min(1e-12)
        return loss.mean()


def make_loss(cfg: TCNConfig, weights: np.ndarray) -> nn.Module:
    """CE có trọng số hoặc focal theo ``cfg.loss``."""
    w = torch.as_tensor(weights, dtype=torch.float32)
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_gamma, w)
    return nn.CrossEntropyLoss(weight=w)


# --------------------------------------------------------------------------- suy luận


@torch.no_grad()
def predict_proba(
    model: TCN, normalizer: FeatureNormalizer, x: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    """Xác suất (N, C) cho các cửa sổ thô (N, T, NUM_INPUT_DIMS)."""
    model.eval()
    xn = normalizer.transform(x)
    outs = []
    for i in range(0, len(xn), batch_size):
        logits = model(torch.from_numpy(xn[i : i + batch_size]))
        outs.append(torch.softmax(logits, dim=-1).numpy())
    if not outs:
        return np.zeros((0, model.head.out_features), dtype=np.float32)
    return np.concatenate(outs, axis=0)


def save_checkpoint(path: str, model: TCN, cfg: TCNConfig, extra: dict[str, Any]) -> None:
    """Lưu trạng thái mô hình + cấu hình TCN + metadata (chuẩn hóa, nhãn, cờ dữ liệu)."""
    torch.save(
        {"model_state": model.state_dict(), "tcn_config": cfg.model_dump(mode="json"), **extra},
        path,
    )


def load_checkpoint(path: str) -> tuple[TCN, FeatureNormalizer, dict[str, Any]]:
    """Nạp (mô hình ở chế độ eval, bộ chuẩn hóa, toàn bộ metadata)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = TCNConfig.model_validate(ckpt["tcn_config"])
    model = TCN(cfg, in_dims=int(ckpt.get("num_input_dims", NUM_INPUT_DIMS)))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, FeatureNormalizer.from_dict(ckpt["normalizer"]), ckpt

"""Mô hình khó nuốt cấp phiên: LightGBM, hồi quy logistic, baseline luật ngưỡng.

Bài toán: phân loại nhị phân trên vector đặc trưng phiên (``features/session_features.py``).
Nhãn dương theo ``difficulty.target``:
    - ``outcome``  : outcome thật = DIFFICULTY_SWALLOWING (mặc định; đây là xác suất p_sess mà
                     decision gate dùng);
    - ``any_flag`` : phiên có ít nhất một cờ khó nuốt (difficulty_flags không rỗng).

Mọi mô hình có cùng giao diện: ``fit(X, y)``, ``predict_proba(X) -> (N,)`` xác suất lớp dương,
``native_importance()`` (None nếu không có). Mức quan trọng so sánh được giữa các mô hình là
``permutation_importance`` (tăng Brier score khi xáo trộn một cột), tính trên tập đánh giá.

Baseline luật: dương nếu num_sips >= multiple_sips_min, hoặc duration_sec > long_duration_sec,
hoặc num_cough_events >= cough_min, hoặc num_retries >= retry_min, hoặc chewing_flag.
Các ngưỡng là GIÁ TRỊ KHỞI TẠO.

Cần scikit-learn (nhóm ``ml``). LightGBM là tùy chọn: thiếu thì GBM dùng sklearn
GradientBoostingClassifier (theo đặc tả).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from medtrack.config import AppConfig, DifficultyConfig
from medtrack.data.annotations import SessionRecord
from medtrack.features.session_features import SESSION_FEATURE_NAMES, SESSION_INDEX
from medtrack.schemas import DifficultyFlag, Outcome

MODEL_NAMES: tuple[str, ...] = ("gbm", "logistic", "rule")


class DifficultyModel(Protocol):
    name: str

    def fit(self, x: np.ndarray, y: np.ndarray) -> DifficultyModel: ...
    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...
    def native_importance(self) -> dict[str, float] | None: ...


def session_target(rec: SessionRecord, target: str) -> int:
    """Nhãn nhị phân của một phiên theo ``difficulty.target``."""
    if target == "outcome":
        return int(rec.outcome == Outcome.DIFFICULTY_SWALLOWING)
    if target == "any_flag":
        return int(bool(rec.difficulty_flags))
    raise ValueError(f"target không hợp lệ: {target}")


# --------------------------------------------------------------------------- luật


def rule_flags(x_row: np.ndarray, cfg: DifficultyConfig) -> list[DifficultyFlag]:
    """Các cờ khó nuốt mà luật ngưỡng bật cho một phiên."""
    f = {n: float(x_row[i]) for n, i in SESSION_INDEX.items()}
    flags = []
    if f["num_sips"] >= cfg.multiple_sips_min:
        flags.append(DifficultyFlag.MULTIPLE_SIPS)
    if f["duration_sec"] > cfg.long_duration_sec:
        flags.append(DifficultyFlag.LONG_DURATION)
    if f["num_cough_events"] >= cfg.cough_min:
        flags.append(DifficultyFlag.COUGH)
    if f["num_retries"] >= cfg.retry_min:
        flags.append(DifficultyFlag.RETRY)
    if f["chewing_flag"] >= 0.5:
        flags.append(DifficultyFlag.CHEWING)
    if f["spit_out_flag"] >= 0.5:
        flags.append(DifficultyFlag.SPIT_OUT)
    return flags


#: Cờ được luật dùng để kết luận khó nuốt (nhổ thuốc thuộc SUSPECTED_NOT_SWALLOWED, không tính).
RULE_POSITIVE_FLAGS = frozenset(
    {
        DifficultyFlag.MULTIPLE_SIPS,
        DifficultyFlag.LONG_DURATION,
        DifficultyFlag.COUGH,
        DifficultyFlag.RETRY,
        DifficultyFlag.CHEWING,
    }
)


class RuleModel:
    """Baseline luật ngưỡng; không học. Xác suất 1.0 nếu có cờ dương, ngược lại 0.0."""

    name = "rule"

    def __init__(self, cfg: DifficultyConfig) -> None:
        self.cfg = cfg

    def fit(self, x: np.ndarray, y: np.ndarray) -> RuleModel:
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.array(
            [float(bool(set(rule_flags(r, self.cfg)) & RULE_POSITIVE_FLAGS)) for r in x],
            dtype=np.float64,
        )

    def native_importance(self) -> dict[str, float] | None:
        return None


# --------------------------------------------------------------------------- học máy


def _check_xy(x: np.ndarray, y: np.ndarray) -> None:
    if x.ndim != 2 or x.shape[1] != len(SESSION_FEATURE_NAMES):
        raise ValueError(f"X phải có dạng (N, {len(SESSION_FEATURE_NAMES)})")
    if len(np.unique(y)) < 2:
        raise ValueError("Tập huấn luyện cần cả hai lớp (có và không khó nuốt)")


class LogisticModel:
    """Chuẩn hóa + hồi quy logistic (class_weight cân bằng vì lớp dương hiếm)."""

    name = "logistic"

    def __init__(self, cfg: DifficultyConfig, seed: int) -> None:
        import inspect

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # scikit-learn >= 1.10 đổi C thành alpha = 1/C (cùng kết quả); C bị loại bỏ ở 1.14.
        reg = (
            {"alpha": 1.0 / cfg.logistic.C}
            if "alpha" in inspect.signature(LogisticRegression).parameters
            else {"C": cfg.logistic.C}
        )
        self.pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                **reg,
                max_iter=cfg.logistic.max_iter,
                class_weight="balanced",
                random_state=seed,
            ),
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticModel:
        _check_xy(x, y)
        self.pipe.fit(x, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(x)[:, 1]

    def native_importance(self) -> dict[str, float] | None:
        """|hệ số| trên đặc trưng đã chuẩn hóa."""
        coef = self.pipe[-1].coef_[0]
        return {n: float(abs(c)) for n, c in zip(SESSION_FEATURE_NAMES, coef, strict=True)}


class GBMModel:
    """Gradient boosting: LightGBM nếu đã cài, nếu không thì sklearn GradientBoostingClassifier.

    Cả hai đều cân bằng lớp (LightGBM: ``class_weight``; sklearn: ``sample_weight``) và tất định
    theo seed. ``backend`` cho biết bản nào được dùng (ghi vào metrics và report).
    """

    name = "gbm"

    def __init__(self, cfg: DifficultyConfig, seed: int, backend: str | None = None) -> None:
        p = cfg.lightgbm
        if backend is None:
            try:
                import lightgbm  # noqa: F401

                backend = "lightgbm"
            except ImportError:
                backend = "sklearn"
        self.backend = backend
        if backend == "lightgbm":
            from lightgbm import LGBMClassifier

            self.clf = LGBMClassifier(
                n_estimators=p.n_estimators,
                learning_rate=p.learning_rate,
                num_leaves=p.num_leaves,
                min_child_samples=p.min_child_samples,
                subsample=p.subsample,
                subsample_freq=1 if p.subsample < 1.0 else 0,  # không có thì subsample bị bỏ qua
                colsample_bytree=p.colsample_bytree,
                reg_lambda=p.reg_lambda,
                class_weight="balanced",
                random_state=seed,
                deterministic=True,
                n_jobs=1,
                verbose=-1,
            )
        elif backend == "sklearn":
            from sklearn.ensemble import GradientBoostingClassifier

            # Ánh xạ gần đúng tham số: num_leaves -> max_leaf_nodes, colsample -> max_features.
            self.clf = GradientBoostingClassifier(
                n_estimators=p.n_estimators,
                learning_rate=p.learning_rate,
                max_leaf_nodes=max(2, p.num_leaves),
                min_samples_leaf=p.min_child_samples,
                subsample=p.subsample,
                max_features=p.colsample_bytree,
                random_state=seed,
            )
        else:
            raise ValueError(f"backend không hợp lệ: {backend}")

    def fit(self, x: np.ndarray, y: np.ndarray) -> GBMModel:
        _check_xy(x, y)
        if self.backend == "sklearn":
            counts = np.bincount(y, minlength=2).astype(np.float64)
            w = (len(y) / (2.0 * counts))[y]
            self.clf.fit(x, y, sample_weight=w)
        else:
            self.clf.fit(x, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(x)[:, 1]

    def native_importance(self) -> dict[str, float] | None:
        """LightGBM: tổng gain; sklearn: mức giảm impurity chuẩn hóa."""
        if self.backend == "lightgbm":
            imp = self.clf.booster_.feature_importance(importance_type="gain")
        else:
            imp = self.clf.feature_importances_
        return {n: float(g) for n, g in zip(SESSION_FEATURE_NAMES, imp, strict=True)}


def make_model(name: str, cfg: AppConfig) -> DifficultyModel:
    """Tạo mô hình theo tên (gbm | logistic | rule)."""
    if name == "gbm":
        return GBMModel(cfg.difficulty, cfg.project.seed)
    if name == "logistic":
        return LogisticModel(cfg.difficulty, cfg.project.seed)
    if name == "rule":
        return RuleModel(cfg.difficulty)
    raise ValueError(f"mô hình không hợp lệ: {name} (chọn {MODEL_NAMES})")


# --------------------------------------------------------------------------- mức quan trọng


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Brier score (càng nhỏ càng tốt)."""
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y)) ** 2))


def permutation_importance(
    model: DifficultyModel,
    x: np.ndarray,
    y: np.ndarray,
    n_repeats: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Tăng Brier khi xáo trộn từng cột: {tên: {"mean", "std"}}. >0 nghĩa là cột có ích."""
    rng = np.random.default_rng(seed)
    base = brier(y, model.predict_proba(x))
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(SESSION_FEATURE_NAMES):
        deltas = []
        for _ in range(n_repeats):
            xp = x.copy()
            xp[:, j] = xp[rng.permutation(len(xp)), j]
            deltas.append(brier(y, model.predict_proba(xp)) - base)
        out[name] = {"mean": float(np.mean(deltas)), "std": float(np.std(deltas))}
    return out


# --------------------------------------------------------------------------- lưu / nạp


def save_model(path: str | Path, model: DifficultyModel, meta: dict[str, Any]) -> None:
    """Lưu bằng pickle (chỉ nạp lại tệp do chính bạn tạo)."""
    with Path(path).open("wb") as fh:
        pickle.dump({"model": model, "feature_names": list(SESSION_FEATURE_NAMES), **meta}, fh)


def load_model(path: str | Path) -> tuple[DifficultyModel, dict[str, Any]]:
    """Nạp mô hình đã lưu; kiểm tra danh sách đặc trưng khớp phiên bản mã hiện tại."""
    with Path(path).open("rb") as fh:
        obj = pickle.load(fh)  # noqa: S301 - chỉ nạp tệp do medtrack tạo
    if obj.get("feature_names") != list(SESSION_FEATURE_NAMES):
        raise ValueError("Danh sách đặc trưng phiên trong tệp không khớp mã hiện tại")
    model = obj.pop("model")
    return model, obj

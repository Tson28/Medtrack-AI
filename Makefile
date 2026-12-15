PY ?= python

.PHONY: install lint format test synthetic feature-spec reproduce clean

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

format:
	$(PY) -m ruff format src tests scripts
	$(PY) -m ruff check --fix src tests scripts

test:
	$(PY) -m pytest

# 10 người giả x tất cả kịch bản S1-S8 -> chia theo subject -> validate
synthetic:
	$(PY) -m medtrack synthetic data/synthetic --subjects 10 --seed 0

# Một lệnh: dữ liệu tổng hợp -> huấn luyện -> gate -> ablation A-F -> độ bền -> báo cáo -> ONNX
reproduce:
	$(PY) -m medtrack reproduce --out results/reproduce --seed 0

feature-spec:
	$(PY) scripts/gen_feature_spec.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info

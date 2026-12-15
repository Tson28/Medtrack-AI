#!/usr/bin/env bash
# 10 người giả x kịch bản S1-S8 -> chia theo subject -> validate (thoát mã 1 nếu có lỗi).
set -euo pipefail
python -m medtrack synthetic "${1:-data/synthetic}" --subjects 10 --seed 0

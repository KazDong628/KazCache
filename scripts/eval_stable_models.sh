#!/usr/bin/env bash
# 一键：对所有已支持的 LDM 模型边采样边评估（bedroom / church / imagenet / stable）。
#
# 标定与评估对齐说明：
#   - mainldm/fixDPS_cachequant_*.py、iterDPS_cachequant_*.py 将结果写入
#     calibration/seed<SEED>/*_fixprefix*.pth 或 *_iterfix*.pth，键名为 final_interval_seq。
#   - 若与采样 --base_seed 不同，请设置环境变量 CALIB_SEED 或传 --calibration_seed。
#   - --calib_feature_type 须与标定脚本的 --feature_type（x0/xt）一致。
#   - 在线标定仍可用 calibration/auto；优先使用 auto 缓存，其次 seed 目录，再 legacy/在线。
#
# 环境变量（可选）：
#   EVAL_ROOT、NUM_SAMPLES、DDIM_STEPS、MODELS、CALIB_SEED、CALIB_FEATURE、PREFIX_ANCHORS
# 命令行额外参数会原样传给 run_and_eval_metrics.py，例如：
#   ./scripts/eval_all_models.sh --calibration_seed 1243 --no_skip_completed
#
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EVAL_ROOT="${EVAL_ROOT:-./eval_samples_v2}"
NUM_SAMPLES="${NUM_SAMPLES:-99}"
DDIM_STEPS="${DDIM_STEPS:-100}"
MODELS="${MODELS:-bedroom,church,imagenet,stable}"
# 与 fixDPS/iterDPS 默认 --seed（1234+9）对齐时可 export CALIB_SEED=1243
CALIB_SEED="${CALIB_SEED:-}"
CALIB_FEATURE="${CALIB_FEATURE:-x0}"
PREFIX_ANCHORS="${PREFIX_ANCHORS:-2}"

EXTRA=()
if [[ -n "${CALIB_SEED}" ]]; then
  EXTRA+=(--calibration_seed "${CALIB_SEED}")
fi
# 2,3,4,5,6,7,8,10
exec python scripts/run_and_eval_metrics.py \
  --eval_root "${EVAL_ROOT}" \
  --num_samples "${NUM_SAMPLES}" \
  --ddim_steps "${DDIM_STEPS}" \
  --replicate_intervals 2,3,4,5,6,7,8,10 \
  --models "${MODELS}" \
  --calibration_dir ./calibration \
  --prefix_anchor_count "${PREFIX_ANCHORS}" \
  --calib_feature_type "${CALIB_FEATURE}" \
  "${EXTRA[@]}" \
  "$@"

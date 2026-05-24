#!/usr/bin/env bash
# 示例：T=100、N∈{3,5,8}、dps_mode 扫描（按你的权重路径与下游采样脚本自行替换占位符）。
# Uniform：对应各 cali 脚本不加 --dps_steps（或 --dps_steps 为 false），会得到 uni 与均匀 interval_seq。
# standard / fix_dps / iter_fix_dps：先跑对应 cali 生成 .pth，再在采样脚本里 load_calibration_interval_seq。

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STEPS=100
Ns=(3 5 8)
# modes: uniform 在采样侧用均匀步长；其余需先有 calibration/*.pth
MODES=(uniform standard fix_dps iter_fix_dps)

echo "1) 对每个 (数据集, N, dps_mode) 运行标定（仅 non-uniform 模式需要 --dps_steps）："
echo "   e.g. python mainldm/sample_cachequant_church_cali.py --ddim_steps ${STEPS} --replicate_interval 5 --dps_steps --dps_mode fix_dps"
echo
echo "2) 用相同随机种子生成：参考分支（无 Cache / 或每步重算）与 加速分支，保存为两套文件夹。"
echo
echo "3) 质量指标："
echo "   python scripts/eval_paired_folders.py --ref OUT/ref --pred OUT/run --latency_fp_sec T0 --latency_run_sec T1"
echo
echo "矩阵（记录到表格即可）："
printf "%-12s %-6s %-14s\n" "checkpoint" "N" "dps_mode"
for N in "${Ns[@]}"; do
  for M in "${MODES[@]}"; do
    printf "%-12s %-6s %-14s\n" "(your ckpt)" "$N" "$M"
  done
done

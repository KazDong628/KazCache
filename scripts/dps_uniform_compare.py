#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
原始 ``mainldm_origin/DPS_*_cali.py`` 只写出 Fisher DPS 最优间隔（``dps_opt``）或均匀间隔公式（``uni``）。
本脚本在同一套随机种子与目录结构下，只做两类推理并与 no-cache 参考图对齐评估：

- **uniform**：与 ``DPS_*_cali.py`` 中 ``else`` 分支一致（``dps_interval_online.uniform_interval_*``）。
- **hook_standard**：优先加载离线标定 ``./calibration/…_dps_opt.pth``（与 ``legacy_calibration_path`` 命名一致），
  等同于原始脚本里 ``--dps_steps`` 得到的 ``interval_seq``；若无文件则按 ``run_and_eval_metrics`` 在线算 Fisher。

**前置**：请先在各仓库根目录运行对应的 ``DPS_*_cali.py`` 并开启 ``--dps_steps``，生成::

    calibration/stable{ddim}_cache{n}_{benchmark}_dps_opt.pth   # benchmark 默认 parti
    calibration/imageNet{ddim}_cache{n}_dps_opt.pth
    calibration/church{ddim}_cache{n}_dps_opt.pth
    calibration/bedroom{ddim}_cache{n}_dps_opt.pth

默认超参与各 ``DPS_*_cali.py`` 的 argparse 默认值对齐（见下方 PRESETS）。

用法示例::

    cd /path/to/CacheQuant-main

    # 仅 Stable（ddim=50, replicate_interval=5, parti）
    python scripts/dps_uniform_compare.py infer --model stable --eval_root ./eval_dps_uni

    # 仅评估（推理已完成）
    python scripts/dps_uniform_compare.py eval --model stable --eval_root ./eval_dps_uni

    # 推理 + 评估
    python scripts/dps_uniform_compare.py both --model imagenet --eval_root ./eval_dps_uni --num_samples 64

多模型请多次调用或直接用 ``scripts/run_and_eval_metrics.py --strategies uniform,hook_standard``。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PRESETS = {
    # 与 mainldm_origin/DPS_stable_cali.py 默认一致
    "stable": {
        "ddim_steps": 50,
        "replicate_interval": 5,
        "stable_benchmark": "parti",
        "stable_scale": 7.5,
        "stable_H": 512,
        "stable_W": 512,
        "stable_f": 8,
        "stable_C": 4,
        "stable_prompt": "a professional photograph of a landscape",
        "stable_prompt_file": str(REPO / "mainldm/prompt/PartiPrompts.txt"),
        "calibration_seed": 1243,  # 1234+9，与 DPS_stable_cali 默认 seed 一致
        "base_seed": 1243,
    },
    # DPS_imagenet_cali.py
    "imagenet": {
        "ddim_steps": 250,
        "replicate_interval": 20,
        "imagenet_scale": 1.5,
        "num_classes": 1000,
        "calibration_seed": 1243,
        "base_seed": 1243,
    },
    # DPS_church_cali.py（脚本默认 dps_steps=False，跑 DPS 时请显式 --dps_steps）
    "church": {
        "ddim_steps": 100,
        "replicate_interval": 2,
        "calibration_seed": 1243,
        "base_seed": 1243,
    },
    # DPS_bedroom_cali.py
    "bedroom": {
        "ddim_steps": 100,
        "replicate_interval": 2,
        "calibration_seed": 1243,
        "base_seed": 1243,
    },
}

STRATEGIES = ("uniform", "hook_standard")


def _load_run_and_eval():
    p = REPO / "scripts" / "run_and_eval_metrics.py"
    spec = importlib.util.spec_from_file_location("run_and_eval_metrics", str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _build_run_args(ns: argparse.Namespace):
    """构造与 run_and_eval_metrics.main() 中 args 兼容的 Namespace。"""
    model = ns.model
    preset = PRESETS[model]
    rint = str(ns.replicate_interval if ns.replicate_interval is not None else preset["replicate_interval"])

    args = argparse.Namespace()
    args.eval_root = str(Path(ns.eval_root).resolve())
    args.ddim_steps = int(ns.ddim_steps if ns.ddim_steps is not None else preset["ddim_steps"])
    args.replicate_intervals = rint
    args.models = model
    args.num_samples = int(ns.num_samples)
    args.base_seed = int(ns.base_seed if ns.base_seed is not None else preset.get("base_seed", 1234))
    args.ddim_eta = float(ns.ddim_eta)
    args.calibration_dir = str(Path(ns.calibration_dir).resolve())
    args.imagenet_scale = float(
        ns.imagenet_scale if ns.imagenet_scale is not None else preset.get("imagenet_scale", 1.5)
    )
    args.num_classes = int(ns.num_classes if ns.num_classes is not None else preset.get("num_classes", 1000))
    args.stable_scale = float(ns.stable_scale if ns.stable_scale is not None else preset.get("stable_scale", 7.5))
    args.stable_prompt = str(ns.stable_prompt if ns.stable_prompt else preset.get("stable_prompt", ""))
    args.stable_H = int(ns.stable_H if ns.stable_H is not None else preset.get("stable_H", 512))
    args.stable_W = int(ns.stable_W if ns.stable_W is not None else preset.get("stable_W", 512))
    args.stable_f = int(ns.stable_f if ns.stable_f is not None else preset.get("stable_f", 8))
    args.stable_C = int(ns.stable_C if ns.stable_C is not None else preset.get("stable_C", 4))
    args.stable_benchmark = str(
        ns.stable_benchmark if ns.stable_benchmark else preset.get("stable_benchmark", "parti")
    )
    args.stable_calib_num_samples = int(getattr(ns, "stable_calib_num_samples", 256))
    default_pf = preset.get("stable_prompt_file")
    args.stable_prompt_file = (
        str(Path(ns.stable_prompt_file).resolve())
        if ns.stable_prompt_file
        else (default_pf if default_pf else str(REPO / "mainldm/prompt/PartTestPrompt.txt"))
    )
    args.auto_calibration_dir = str(Path(ns.auto_calibration_dir).resolve())
    args.no_save_online_calibration = bool(ns.no_save_online_calibration)
    args.calib_batch = int(ns.calib_batch)
    args.prefix_anchor_count = int(ns.prefix_anchor_count)
    calib_seed = ns.calibration_seed if ns.calibration_seed is not None else preset.get("calibration_seed")
    args.calibration_seed = int(calib_seed) if calib_seed is not None else None
    args.calib_feature_type = str(ns.calib_feature_type)
    args.iter_max_rounds = int(ns.iter_max_rounds)
    args.iter_anchors_per_round = ns.iter_anchors_per_round
    args.fixdps_use_fisher_base = bool(ns.fixdps_use_fisher_base)
    args.strategies = ",".join(STRATEGIES)
    args.no_eval = True
    args.excel_utf8_bom = False
    args.merge_eval_results = False
    args.no_skip_completed = bool(ns.no_skip_completed)
    args.skip_completed = not args.no_skip_completed
    return args


def _run_infer(ns: argparse.Namespace) -> None:
    os.chdir(REPO)
    mod = _load_run_and_eval()
    args = _build_run_args(ns)
    eval_root = Path(args.eval_root)
    eval_root.mkdir(parents=True, exist_ok=True)

    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    intervals = [int(x.strip()) for x in args.replicate_intervals.split(",") if x.strip()]
    mod.run_one_model(ns.model, args, intervals, eval_root, device, list(STRATEGIES))


def _run_eval(ns: argparse.Namespace) -> None:
    os.chdir(REPO)
    preset = PRESETS[ns.model]
    ddim = int(ns.ddim_steps if ns.ddim_steps is not None else preset["ddim_steps"])
    rint = ns.replicate_interval if ns.replicate_interval is not None else preset["replicate_interval"]
    eval_root = Path(ns.eval_root).resolve()
    cmd = [
        sys.executable,
        str(REPO / "scripts/batch_eval_metrics.py"),
        "--eval_root",
        str(eval_root),
        "--ddim_steps",
        str(ddim),
        "--replicate_intervals",
        str(rint),
        "--models",
        ns.model,
        "--strategies",
        ",".join(STRATEGIES),
        "--out_csv",
        str(eval_root / "eval_metrics_ddim{}.csv".format(ddim)),
        "--manifest_csv",
        str(eval_root / "eval_images_manifest.csv"),
        "--summary_md",
        str(eval_root / "eval_results_summary.md"),
        "--json_out",
        str(eval_root / "eval_results.json"),
    ]
    if ns.excel_utf8_bom:
        cmd.append("--excel_utf8_bom")
    if ns.merge_eval_results:
        cmd.append("--merge_into_existing")
    print("运行:", " ".join(cmd))
    subprocess.check_call(cmd)


def _write_sidecar(eval_root: Path, model: str, ns: argparse.Namespace) -> None:
    preset = PRESETS[model]
    ddim = int(ns.ddim_steps if ns.ddim_steps is not None else preset["ddim_steps"])
    rint = ns.replicate_interval if ns.replicate_interval is not None else preset["replicate_interval"]
    info = {
        "purpose": "DPS (offline *_dps_opt.pth via hook_standard) vs Uniform",
        "model": model,
        "ddim_steps": ddim,
        "replicate_interval": rint,
        "strategies": list(STRATEGIES),
        "calibration_dir": str(Path(ns.calibration_dir).resolve()),
        "preset_defaults": preset,
    }
    p = eval_root / "dps_uniform_compare_run.json"
    eval_root.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", p)


def main():
    ap = argparse.ArgumentParser(description="DPS vs Uniform：推理与评估（uniform + hook_standard）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(c):
        c.add_argument("--model", required=True, choices=list(PRESETS.keys()))
        c.add_argument("--eval_root", type=str, default="./eval_dps_uniform")
        c.add_argument("--ddim_steps", type=int, default=None, help="默认随模型 PRESET")
        c.add_argument(
            "--replicate_interval",
            type=int,
            default=None,
            dest="replicate_interval",
            help="对应 DPS_*_cali 的 --replicate_interval；默认 PRESET",
        )
        c.add_argument("--calibration_dir", type=str, default="./calibration")

    pinfer = sub.add_parser("infer", help="只生成 nocache_ref + uniform + hook_standard")
    add_common(pinfer)
    pinfer.add_argument("--num_samples", type=int, default=16)
    pinfer.add_argument("--base_seed", type=int, default=None)
    pinfer.add_argument("--ddim_eta", type=float, default=0.0)
    pinfer.add_argument("--imagenet_scale", type=float, default=None)
    pinfer.add_argument("--num_classes", type=int, default=None)
    pinfer.add_argument("--stable_scale", type=float, default=None)
    pinfer.add_argument("--stable_prompt", type=str, default="")
    pinfer.add_argument("--stable_prompt_file", type=str, default=None)
    pinfer.add_argument("--stable_H", type=int, default=None)
    pinfer.add_argument("--stable_W", type=int, default=None)
    pinfer.add_argument("--stable_f", type=int, default=None)
    pinfer.add_argument("--stable_C", type=int, default=None)
    pinfer.add_argument("--stable_benchmark", type=str, default=None)
    pinfer.add_argument("--stable_calib_num_samples", type=int, default=256)
    pinfer.add_argument("--auto_calibration_dir", type=str, default="./calibration/auto")
    pinfer.add_argument("--no_save_online_calibration", action="store_true")
    pinfer.add_argument("--calib_batch", type=int, default=8)
    pinfer.add_argument("--prefix_anchor_count", type=int, default=2)
    pinfer.add_argument("--calibration_seed", type=int, default=None)
    pinfer.add_argument("--calib_feature_type", type=str, default="x0")
    pinfer.add_argument("--iter_max_rounds", type=int, default=10)
    pinfer.add_argument("--iter_anchors_per_round", type=int, default=None)
    pinfer.add_argument("--fixdps_use_fisher_base", action="store_true")
    pinfer.add_argument("--no_skip_completed", action="store_true")

    peval = sub.add_parser("eval", help="对已生成目录跑 batch_eval_metrics")
    add_common(peval)
    peval.add_argument("--excel_utf8_bom", action="store_true")
    peval.add_argument("--merge_eval_results", action="store_true")

    pboth = sub.add_parser("both", help="infer 然后 eval")
    add_common(pboth)
    pboth.add_argument("--num_samples", type=int, default=16)
    pboth.add_argument("--base_seed", type=int, default=None)
    pboth.add_argument("--ddim_eta", type=float, default=0.0)
    pboth.add_argument("--imagenet_scale", type=float, default=None)
    pboth.add_argument("--num_classes", type=int, default=None)
    pboth.add_argument("--stable_scale", type=float, default=None)
    pboth.add_argument("--stable_prompt", type=str, default="")
    pboth.add_argument("--stable_prompt_file", type=str, default=None)
    pboth.add_argument("--stable_H", type=int, default=None)
    pboth.add_argument("--stable_W", type=int, default=None)
    pboth.add_argument("--stable_f", type=int, default=None)
    pboth.add_argument("--stable_C", type=int, default=None)
    pboth.add_argument("--stable_benchmark", type=str, default=None)
    pboth.add_argument("--stable_calib_num_samples", type=int, default=256)
    pboth.add_argument("--auto_calibration_dir", type=str, default="./calibration/auto")
    pboth.add_argument("--no_save_online_calibration", action="store_true")
    pboth.add_argument("--calib_batch", type=int, default=8)
    pboth.add_argument("--prefix_anchor_count", type=int, default=2)
    pboth.add_argument("--calibration_seed", type=int, default=None)
    pboth.add_argument("--calib_feature_type", type=str, default="x0")
    pboth.add_argument("--iter_max_rounds", type=int, default=10)
    pboth.add_argument("--iter_anchors_per_round", type=int, default=None)
    pboth.add_argument("--fixdps_use_fisher_base", action="store_true")
    pboth.add_argument("--no_skip_completed", action="store_true")
    pboth.add_argument("--excel_utf8_bom", action="store_true")
    pboth.add_argument("--merge_eval_results", action="store_true")

    args = ap.parse_args()
    er = Path(args.eval_root).resolve()
    _write_sidecar(er, args.model, args)

    if args.cmd == "infer":
        _run_infer(args)
    elif args.cmd == "eval":
        _run_eval(args)
    else:
        _run_infer(args)
        _run_eval(args)


if __name__ == "__main__":
    main()

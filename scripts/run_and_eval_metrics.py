#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
边跑模型边评估：对每个 model 先在同一批随机种子下生成 no-cache 参考图，
再对各 replicate_interval × strategy 生成 pred，写入 eval_root 目录结构，
最后调用 batch_eval_metrics.py 汇总指标，并在 eval_root 写出：
``eval_metrics_ddim*.csv``、``eval_images_manifest.csv``（全部图片路径）、
``eval_results_summary.md``、``eval_results.json``、``eval_run_info.json``。

若无标定文件，将对 hook（特征）与 x0（pred_x0 轨迹）在线跑 DPS / fixDPS / iterFixDPS，
并可写入 calibration/auto/ 缓存。解析顺序：auto/ →（仅 x0_* fix/iter）calibration/seed<seed>/*_fixprefix|iterfix*.pth
→ 旧版 legacy（hook_*）→ 在线。
其中 ``hook_fix_dps`` / ``hook_iter_fix_dps`` 在线使用 UNet hook 特征 + ``quant.history_aware_dps``；
``x0_fix_dps`` / ``x0_iter_fix_dps`` 在线与 ``mainldm/fixDPS_*`` / ``iterDPS_*`` 同源（手动 DDIM x0|xt）；standard 仍为 hook / pred_x0 + Fisher DPS。

Stable 默认使用 ``mainldm/prompt/PartiPrompts.txt``：第 ``i`` 张图对应该文件第 ``i`` 行（超出则取模循环）；
在线标定仍取文件前若干行与 ``--calib_batch`` 对齐。

示例::

    cd CacheQuant-main
    python scripts/run_and_eval_metrics.py \\
        --eval_root ./eval_samples \\
        --ddim_steps 100 \\
        --replicate_intervals 2,3,4,5,6,7,8,10 \\
        --models bedroom,church \\
        --num_samples 4 \\
        --calibration_dir ./calibration

不支持 CIFAR-DDPM 时会在列表里跳过并提示（需单独 ddpm 采样管线）。

断点续跑（默认开启）：若某 model 的 nocache_ref、各 interval×strategy 所需的标定缓存（calibration/auto/*.pth
或旧版 calibration/*.pth）以及对应 pred/*.png 均已齐全，则跳过该 model；单个组合也可用同样条件跳过。
使用 ``--no_skip_completed`` 强制全部重算。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image

# -----------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "mainldm") not in sys.path:
    sys.path.insert(0, str(REPO / "mainldm"))
# quant/openaimodel 会间接 import ddpm.*（见 quant/quant_block.py）
if str(REPO / "mainddpm") not in sys.path:
    sys.path.insert(0, str(REPO / "mainddpm"))

# Stable 评估默认与 parti 标定一致的 Parti 词表（一行一词 / 一句）
DEFAULT_STABLE_PROMPT_FILE = REPO / "mainldm/prompt/PartTestPrompt.txt"

import importlib.util

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config

_dio_path = REPO / "scripts" / "dps_interval_online.py"
_dio_spec = importlib.util.spec_from_file_location("dps_interval_online", str(_dio_path))
dio = importlib.util.module_from_spec(_dio_spec)
assert _dio_spec.loader is not None
_dio_spec.loader.exec_module(dio)


def _restore_latency_fp_from_existing_timing(
    eval_root: Path,
    model_key: str,
    intervals: list[int],
    strategies: list[str],
) -> float | None:
    """
    断点续跑跳过 nocache_ref 时 lat_fp 会为 0；从该 model 下任意已有 timing.json
    读取正的 latency_fp_sec 作为 FP 基线，避免汇总阶段 speedup 报错。
    """
    for n in intervals:
        for strat in strategies:
            p = eval_root / model_key / "interval_{}".format(n) / strat / "timing.json"
            if not p.is_file():
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                v = d.get("latency_fp_sec")
                if v is None:
                    continue
                vf = float(v)
                if vf > 0:
                    return vf
            except (json.JSONDecodeError, TypeError, ValueError, OSError):
                continue
    return None


def _load_stable_prompt_lines(prompt_file: str | None, fallback_single: str) -> list[str]:
    """从多行文件加载 Stable 测试文案；路径无效或为空则退回单句 fallback。"""
    if not prompt_file:
        return [fallback_single]
    path = Path(prompt_file).expanduser()
    if not path.is_file():
        return [fallback_single]
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    return lines if lines else [fallback_single]


# (config_yaml, ckpt, kind)
MODELS = {
    "bedroom": (
        str(REPO / "mainldm/models/ldm/lsun_beds256/config.yaml"),
        str(REPO / "mainldm/models/ldm/lsun_beds256/model.ckpt"),
        "lsun",
    ),
    "church": (
        str(REPO / "mainldm/models/ldm/lsun_churches256/config.yaml"),
        str(REPO / "mainldm/models/ldm/lsun_churches256/model.ckpt"),
        "lsun",
    ),
    "imagenet": (
        str(REPO / "mainldm/configs/latent-diffusion/cin256-v2.yaml"),
        str(REPO / "mainldm/models/ldm/cin256/model.ckpt"),
        "imagenet",
    ),
    "stable": (
        str(REPO / "mainldm/configs/stable-diffusion/v1-inference.yaml"),
        str(REPO / "mainldm/models/ldm/stable-diffusion-v1/sd-v1-4.ckpt"),
        "stable",
    ),
}


def _write_eval_run_info(eval_root: Path, args, strategies: list[str]) -> None:
    """记录本次评估配置；每张图路径见 eval_images_manifest.csv。"""
    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eval_root": str(eval_root.resolve()).replace("\\", "/"),
        "ddim_steps": args.ddim_steps,
        "replicate_intervals": args.replicate_intervals,
        "models": args.models,
        "strategies": strategies,
        "num_samples": args.num_samples,
        "base_seed": args.base_seed,
        "calibration_dir": args.calibration_dir,
        "auto_calibration_dir": args.auto_calibration_dir,
        "skip_completed": getattr(args, "skip_completed", True),
        "stable_prompt_file": getattr(args, "stable_prompt_file", None),
        "stable_prompt_fallback": getattr(args, "stable_prompt", ""),
        "calibration_seed": getattr(args, "calibration_seed", None),
        "calib_feature_type": getattr(args, "calib_feature_type", "x0"),
        "stable_calib_num_samples": getattr(args, "stable_calib_num_samples", 256),
        "outputs": {
            "nocache_ref": "{eval_root}/{model}/nocache_ref/",
            "pred": "{eval_root}/{model}/interval_{N}/{strategy}/pred/",
            "metrics_csv": str((eval_root / "eval_metrics_ddim{}.csv".format(args.ddim_steps)).resolve()).replace(
                "\\", "/"
            ),
            "manifest_csv": str((eval_root / "eval_images_manifest.csv").resolve()).replace("\\", "/"),
            "summary_md": str((eval_root / "eval_results_summary.md").resolve()).replace("\\", "/"),
            "results_json": str((eval_root / "eval_results.json").resolve()).replace("\\", "/"),
        },
    }
    p = eval_root / "eval_run_info.json"
    p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", p)


def load_model_from_config(config_path: str, ckpt: str):
    print("Loading", ckpt)
    config = OmegaConf.load(config_path)
    pl_sd = torch.load(ckpt, map_location="cpu")
    sd = pl_sd["state_dict"] if isinstance(pl_sd, dict) and "state_dict" in pl_sd else pl_sd
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model.cuda()
    model.eval()
    return model


def _save_decoded(model, latent: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        x = model.decode_first_stage(latent)
    x = torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)
    img = 255.0 * rearrange(x[0].cpu().numpy(), "c h w -> h w c")
    Image.fromarray(img.astype(np.uint8)).save(str(path))


def _eval_pngs_complete(out_dir: Path, num_samples: int) -> bool:
    """检查是否已有 {:05d}.png … 共 num_samples 张。"""
    if num_samples <= 0:
        return True
    for i in range(num_samples):
        if not (out_dir / "{:05d}.png".format(i)).is_file():
            return False
    return True


def _clean_globalvar():
    try:
        import ldm.globalvar as globalvar

        globalvar.removeInput()
    except Exception:
        pass


def sample_lsun(
    model,
    *,
    ddim_steps: int,
    eta: float,
    no_cache: bool,
    slow_steps: list[int] | None,
    x_T: torch.Tensor,
) -> torch.Tensor:
    model.model.reset_no_cache(no_cache)
    sp = list(range(ddim_steps)) if slow_steps is None else slow_steps
    sampler = DDIMSampler(model, slow_steps=sp)
    shape = list(x_T.shape[1:])
    bs = x_T.shape[0]
    with torch.no_grad():
        z, _ = sampler.sample(
            ddim_steps,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            x_T=x_T,
        )
    _clean_globalvar()
    return z


def sample_imagenet(
    model,
    *,
    ddim_steps: int,
    eta: float,
    scale: float,
    no_cache: bool,
    slow_steps: list[int] | None,
    x_T: torch.Tensor,
    c,
    uc,
) -> torch.Tensor:
    model.model.reset_no_cache(no_cache)
    sp = list(range(ddim_steps)) if slow_steps is None else slow_steps
    sampler = DDIMSampler(model, slow_steps=sp)
    shape = list(x_T.shape[1:])
    bs = x_T.shape[0]
    with torch.no_grad():
        z, _ = sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            x_T=x_T,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
        )
    _clean_globalvar()
    return z


def sample_stable(
    model,
    *,
    ddim_steps: int,
    eta: float,
    scale: float,
    no_cache: bool,
    slow_steps: list[int] | None,
    x_T: torch.Tensor,
    c,
    uc,
) -> torch.Tensor:
    model.model.reset_no_cache(no_cache)
    sp = list(range(ddim_steps)) if slow_steps is None else slow_steps
    sampler = DDIMSampler(model, slow_steps=sp)
    shape = list(x_T.shape[1:])
    bs = x_T.shape[0]
    with torch.no_grad():
        z, _ = sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            x_T=x_T,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
        )
    _clean_globalvar()
    return z


def run_one_model(
    model_key: str,
    args,
    intervals: list[int],
    eval_root: Path,
    device: torch.device,
    strategies: list[str],
):
    if model_key not in MODELS:
        print("Unknown model:", model_key)
        return
    cfg, ckpt, kind = MODELS[model_key]
    if not Path(cfg).is_file() or not Path(ckpt).is_file():
        print("跳过 {}：缺少权重或配置 {}".format(model_key, cfg))
        return

    calib_dir = Path(args.calibration_dir).resolve()
    auto_dir = Path(args.auto_calibration_dir).resolve()
    ref_dir_pre = eval_root / model_key / "nocache_ref"

    calib_seed = (
        args.calibration_seed if getattr(args, "calibration_seed", None) is not None else args.base_seed
    )
    if getattr(args, "skip_completed", False):
        all_done = _eval_pngs_complete(ref_dir_pre, args.num_samples)
        if all_done:
            for n in intervals:
                for strat in strategies:
                    pred_d = eval_root / model_key / "interval_{}".format(n) / strat / "pred"
                    if not _eval_pngs_complete(pred_d, args.num_samples):
                        all_done = False
                        break
                    if not dio.calibration_cache_exists(
                        model_key=model_key,
                        strategy=strat,
                        ddim_steps=args.ddim_steps,
                        n=n,
                        calib_dir=calib_dir,
                        auto_calib_dir=auto_dir,
                        stable_benchmark=args.stable_benchmark,
                        prefix_anchor_count=args.prefix_anchor_count,
                        calibration_seed=calib_seed,
                        calib_feature_type=args.calib_feature_type,
                    ):
                        all_done = False
                        break
                if not all_done:
                    break
        if all_done:
            print(
                "跳过 {}（nocache_ref、各 interval×strategy 的标定与 pred 均已存在）".format(model_key)
            )
            return

    model = load_model_from_config(cfg, ckpt)

    # latents / cond
    if kind == "lsun":
        ch = model.model.diffusion_model.in_channels
        hs = model.model.diffusion_model.image_size
        shape_lat = (ch, hs, hs)

        def make_x_T(seed: int) -> torch.Tensor:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            return torch.randn(1, *shape_lat, device=device)

    elif kind == "imagenet":
        shape_lat = (3, 64, 64)

        def cond_pair(label: int):
            uc = model.get_learned_conditioning(
                {model.cond_stage_key: torch.tensor([1000], device=device)}
            )
            c = model.get_learned_conditioning(
                {model.cond_stage_key: torch.tensor([label], device=device)}
            )
            return c, uc

    elif kind == "stable":
        # 与 sample_cachequant_stable_cali.py：shape = [C, H//f, W//f]
        C = args.stable_C
        H, W, f = args.stable_H, args.stable_W, args.stable_f
        shape_lat = (C, H // f, W // f)
        stable_lines = _load_stable_prompt_lines(args.stable_prompt_file, args.stable_prompt)
        if Path(args.stable_prompt_file or "").expanduser().is_file():
            print(
                "  Stable prompts: {} 行来自 {}".format(
                    len(stable_lines), Path(args.stable_prompt_file).expanduser().resolve()
                )
            )
        else:
            print("  Stable prompts: 文件不可用，使用 --stable_prompt 单句")

        def stable_prompt_at(idx: int) -> str:
            return stable_lines[idx % len(stable_lines)]

        def enc_stable(seed: int, prompt: str):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            uc = model.get_learned_conditioning(1 * [""])
            c = model.get_learned_conditioning([prompt])
            x = torch.randn(1, *shape_lat, device=device)
            return x, c, uc

    # ---------- nocache ref ----------
    ref_dir = eval_root / model_key / "nocache_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    t0_ref = time.perf_counter()
    if getattr(args, "skip_completed", False) and _eval_pngs_complete(ref_dir, args.num_samples):
        print("  [resume] 跳过 nocache_ref（已有 {} 张）".format(args.num_samples))
        lat_fp = 0.0
    else:
        for i in range(args.num_samples):
            seed = args.base_seed + i * 9973
            if kind == "lsun":
                x_T = make_x_T(seed)
                z = sample_lsun(
                    model,
                    ddim_steps=args.ddim_steps,
                    eta=args.ddim_eta,
                    no_cache=True,
                    slow_steps=list(range(args.ddim_steps)),
                    x_T=x_T,
                )
            elif kind == "imagenet":
                label = (args.base_seed + i * 4099) % args.num_classes
                c, uc = cond_pair(label)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                x_T = torch.randn(1, *shape_lat, device=device)
                z = sample_imagenet(
                    model,
                    ddim_steps=args.ddim_steps,
                    eta=args.ddim_eta,
                    scale=args.imagenet_scale,
                    no_cache=True,
                    slow_steps=list(range(args.ddim_steps)),
                    x_T=x_T,
                    c=c,
                    uc=uc,
                )
            else:
                x_T, c, uc = enc_stable(seed, stable_prompt_at(i))
                z = sample_stable(
                    model,
                    ddim_steps=args.ddim_steps,
                    eta=args.ddim_eta,
                    scale=args.stable_scale,
                    no_cache=True,
                    slow_steps=list(range(args.ddim_steps)),
                    x_T=x_T,
                    c=c,
                    uc=uc,
                )
            _save_decoded(model, z, ref_dir / "{:05d}.png".format(i))
        torch.cuda.synchronize()
        t_ref = time.perf_counter() - t0_ref
        lat_fp = t_ref / max(1, args.num_samples)

    if lat_fp <= 0.0:
        fb = _restore_latency_fp_from_existing_timing(eval_root, model_key, intervals, strategies)
        if fb is not None:
            lat_fp = fb
            print(
                "  [resume] 跳过 nocache_ref 时已从已有 timing.json 恢复 latency_fp_sec={:.6f}".format(
                    lat_fp
                )
            )

    # ---------- sweeps ----------
    for n in intervals:
        for strat in strategies:
            pred_dir = eval_root / model_key / "interval_{}".format(n) / strat / "pred"
            if getattr(args, "skip_completed", False):
                if _eval_pngs_complete(pred_dir, args.num_samples) and dio.calibration_cache_exists(
                    model_key=model_key,
                    strategy=strat,
                    ddim_steps=args.ddim_steps,
                    n=n,
                    calib_dir=calib_dir,
                    auto_calib_dir=auto_dir,
                    stable_benchmark=args.stable_benchmark,
                    prefix_anchor_count=args.prefix_anchor_count,
                    calibration_seed=calib_seed,
                    calib_feature_type=args.calib_feature_type,
                ):
                    print("  [resume] 跳过 interval={} strat={}（标定与 pred 已齐）".format(n, strat))
                    continue
            try:
                seq = dio.resolve_interval_seq(
                    model,
                    model_key=model_key,
                    kind=kind,
                    strategy=strat,
                    ddim_steps=args.ddim_steps,
                    n=n,
                    calib_dir=calib_dir,
                    auto_calib_dir=auto_dir,
                    stable_benchmark=args.stable_benchmark,
                    save_online=not args.no_save_online_calibration,
                    ddim_eta=args.ddim_eta,
                    imagenet_scale=args.imagenet_scale,
                    stable_scale=args.stable_scale,
                    stable_C=args.stable_C,
                    stable_H=args.stable_H,
                    stable_W=args.stable_W,
                    stable_f=args.stable_f,
                    stable_prompt=args.stable_prompt,
                    stable_prompt_file=args.stable_prompt_file,
                    calib_batch=args.calib_batch,
                    prefix_anchor_count=args.prefix_anchor_count,
                    iter_max_rounds=args.iter_max_rounds,
                    iter_anchors_per_round=args.iter_anchors_per_round,
                    fixdps_use_fisher_base=getattr(
                        args, "fixdps_use_fisher_base", False
                    ),
                    calibration_seed=calib_seed,
                    calib_feature_type=args.calib_feature_type,
                    num_classes=args.num_classes,
                    stable_calib_num_samples=args.stable_calib_num_samples,
                )
            except Exception as e:
                print("  [skip] 无法得到 interval_seq ({}): {}".format(strat, e))
                continue

            pred_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            for i in range(args.num_samples):
                seed = args.base_seed + i * 9973
                if kind == "lsun":
                    x_T = make_x_T(seed)
                    z = sample_lsun(
                        model,
                        ddim_steps=args.ddim_steps,
                        eta=args.ddim_eta,
                        no_cache=False,
                        slow_steps=list(seq),
                        x_T=x_T,
                    )
                elif kind == "imagenet":
                    label = (args.base_seed + i * 4099) % args.num_classes
                    c, uc = cond_pair(label)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    x_T = torch.randn(1, *shape_lat, device=device)
                    z = sample_imagenet(
                        model,
                        ddim_steps=args.ddim_steps,
                        eta=args.ddim_eta,
                        scale=args.imagenet_scale,
                        no_cache=False,
                        slow_steps=list(seq),
                        x_T=x_T,
                        c=c,
                        uc=uc,
                    )
                else:
                    x_T, c, uc = enc_stable(seed, stable_prompt_at(i))
                    z = sample_stable(
                        model,
                        ddim_steps=args.ddim_steps,
                        eta=args.ddim_eta,
                        scale=args.stable_scale,
                        no_cache=False,
                        slow_steps=list(seq),
                        x_T=x_T,
                        c=c,
                        uc=uc,
                    )
                _save_decoded(model, z, pred_dir / "{:05d}.png".format(i))
            torch.cuda.synchronize()
            t_run = time.perf_counter() - t0
            lat_run = t_run / max(1, args.num_samples)
            timing = {
                "latency_fp_sec": float(lat_fp),
                "latency_sec": float(lat_run),
                "replicate_interval": n,
                "strategy": strat,
                "ddim_steps": args.ddim_steps,
            }
            import json

            with open(
                eval_root / model_key / "interval_{}".format(n) / strat / "timing.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(timing, f, indent=2)

    del model
    torch.cuda.empty_cache()
    print("完成 model:", model_key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", type=str, default="./eval_samples")
    ap.add_argument("--ddim_steps", type=int, default=100)
    ap.add_argument("--replicate_intervals", type=str, default="2,3,4,5,6,7,8,10")
    ap.add_argument(
        "--models",
        type=str,
        default="bedroom,church,imagenet,stable",
        help="逗号分隔；不含 cifar（需单独管线）。",
    )
    ap.add_argument("--num_samples", type=int, default=4)
    ap.add_argument("--base_seed", type=int, default=1234)
    ap.add_argument("--ddim_eta", type=float, default=0.0)
    ap.add_argument("--calibration_dir", type=str, default="./calibration")
    ap.add_argument("--imagenet_scale", type=float, default=1.5)
    ap.add_argument("--num_classes", type=int, default=1000)
    ap.add_argument("--stable_scale", type=float, default=7.5)
    ap.add_argument("--stable_prompt", type=str, default="a professional photograph of a landscape")
    ap.add_argument("--stable_H", type=int, default=512)
    ap.add_argument("--stable_W", type=int, default=512)
    ap.add_argument("--stable_f", type=int, default=8)
    ap.add_argument("--stable_C", type=int, default=4)
    ap.add_argument("--stable_benchmark", type=str, default="parti", help="与 stable 标定文件名一致")
    ap.add_argument(
        "--stable_calib_num_samples",
        type=int,
        default=256,
        help="Stable 下 fixDPS/iterFix 在线标定：与 mainldm 脚本 --calib_num_samples 一致（prompt 池抽样规模）",
    )
    ap.add_argument(
        "--stable_prompt_file",
        type=str,
        default=str(DEFAULT_STABLE_PROMPT_FILE),
        help="Stable 测试：多行 prompt 文件，默认 mainldm/prompt/PartiPrompts.txt（第 i 张图用第 i 行，循环）；不存在则仅用 --stable_prompt",
    )
    ap.add_argument(
        "--auto_calibration_dir",
        type=str,
        default="./calibration/auto",
        help="在线计算的 interval_seq 缓存目录",
    )
    ap.add_argument(
        "--no_save_online_calibration",
        action="store_true",
        help="在线 DPS 不把结果写入 calibration/auto",
    )
    ap.add_argument("--calib_batch", type=int, default=8, help="在线 DPS 标定前向的 batch 大小")
    ap.add_argument("--prefix_anchor_count", type=int, default=2)
    ap.add_argument(
        "--calibration_seed",
        type=int,
        default=None,
        help="匹配 calibration/seed<seed>/fixprefix|iterfix*.pth；默认等于 --base_seed。独立标定脚本默认 --seed 1243（1234+9）时常需显式传入。",
    )
    ap.add_argument(
        "--calib_feature_type",
        type=str,
        default="x0",
        choices=["x0", "xt"],
        help="与 mainldm/fixDPS_* / iterDPS_* 的 --feature_type 一致，用于解析 seed 目录下文件名。",
    )
    ap.add_argument("--iter_max_rounds", type=int, default=10)
    ap.add_argument("--iter_anchors_per_round", type=int, default=None)
    ap.add_argument(
        "--fixdps_use_fisher_base",
        action="store_true",
        help="传给 schedule_from_trajectory：仅在 hook/x0 的 fix_dps、iter_fix_dps（tensor）与其中 fixdps_use_fisher_base 分支生效；x0_* fix/iter 走 mainldm 离线链时无效。",
    )
    ap.add_argument(
        "--strategies",
        type=str,
        default=None,
        help="逗号分隔；默认 uniform + hook_* + x0_* 全套",
    )
    ap.add_argument("--no_eval", action="store_true", help="只生成图，不调用 batch_eval_metrics.py")
    ap.add_argument(
        "--excel_utf8_bom",
        action="store_true",
        help="传给 batch_eval_metrics：CSV 带 BOM，Excel 打开不乱码",
    )
    ap.add_argument(
        "--merge_eval_results",
        action="store_true",
        help="传给 batch_eval_metrics：汇总表/manifest/JSON 与已有文件按 model×interval×strategy 合并（覆盖本次跑的模型，其余行保留）",
    )
    ap.add_argument(
        "--no_skip_completed",
        action="store_true",
        help="关闭断点续跑：即使 nocache_ref、标定 pth、pred 已存在也重新计算",
    )
    args = ap.parse_args()
    args.skip_completed = not args.no_skip_completed

    os.chdir(REPO)
    eval_root = Path(args.eval_root).resolve()
    eval_root.mkdir(parents=True, exist_ok=True)

    intervals = [int(x.strip()) for x in args.replicate_intervals.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.strategies:
        strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    else:
        strategies = list(dio.DEFAULT_EVAL_STRATEGIES)

    _write_eval_run_info(eval_root, args, strategies)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mk in models:
        if mk == "cifar":
            print("跳过 cifar：请使用 ddpm/deepcache 单独采样后再 eval_samples 对齐目录。")
            continue
        run_one_model(mk, args, intervals, eval_root, device, strategies)

    if not args.no_eval:
        rint = args.replicate_intervals.replace(" ", "")
        cmd = [
            sys.executable,
            str(REPO / "scripts/batch_eval_metrics.py"),
            "--eval_root",
            str(eval_root),
            "--ddim_steps",
            str(args.ddim_steps),
            "--replicate_intervals",
            rint,
            "--models",
            ",".join([m for m in models if m != "cifar"]),
            "--strategies",
            ",".join(strategies),
            "--out_csv",
            str(eval_root / "eval_metrics_ddim{}.csv".format(args.ddim_steps)),
            "--manifest_csv",
            str(eval_root / "eval_images_manifest.csv"),
            "--summary_md",
            str(eval_root / "eval_results_summary.md"),
            "--json_out",
            str(eval_root / "eval_results.json"),
        ]
        if args.excel_utf8_bom:
            cmd.append("--excel_utf8_bom")
        if args.merge_eval_results:
            cmd.append("--merge_into_existing")
        print("运行:", " ".join(cmd))
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()

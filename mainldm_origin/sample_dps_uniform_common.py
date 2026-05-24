# -*- coding: utf-8 -*-
"""
与 ``DPS_*_cali.py`` 配套的采样 + 多 N 一次性评估（``scripts/batch_eval_metrics.py``）。

- **uniform**：与各 DPS 脚本中 ``get uniform steps`` 的公式一致。
- **hook_standard**：读 ``./calibration/`` 下与 ``scripts/dps_interval_online.legacy_calibration_path`` 同名的 ``*_dps_opt.pth``。

运行方式（在仓库根目录）::

    python mainldm_origin/sample_dps_uniform_bedroom.py --replicate_intervals 2,3,4,5
    python mainldm_origin/sample_dps_uniform_church.py
    python mainldm_origin/sample_dps_uniform_imagenet.py --replicate_intervals 20,40
    python mainldm_origin/sample_dps_uniform_stable.py --replicate_intervals 3,5,7

需预先用各 ``mainldm_origin/DPS_*_cali.py --dps_steps`` 生成对应 ``dps_opt.pth``。
"""

from __future__ import annotations

import argparse
from typing import Optional
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image

# ----------------------------------------------------------------------------- paths
_ORIGIN = Path(__file__).resolve().parent
REPO = _ORIGIN.parent


def _setup_path():
    for p in (REPO, REPO / "mainldm", REPO / "mainddpm"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


_setup_path()

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config
from quant.utils import load_calibration_interval_seq, seed_everything

# 与 scripts/run_and_eval_metrics.MODELS 一致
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

# 与 DPS_*_cali 默认 ddim / 常用扫 N
DDIM_DEFAULT = {
    "bedroom": 100,
    "church": 100,
    "imagenet": 250,
    "stable": 50,
}
DEFAULT_REPLICATE_INTERVALS = {
    "bedroom": "2,3,4,5",
    "church": "2,3,4,5",
    "imagenet": "20,30,40",
    "stable": "3,5,7,10",
}

STRAT_UNIFORM = "uniform"
STRAT_DPS = "hook_standard"  # 与 batch_eval_metrics 子目录名一致

# 与 scripts/dps_interval_online 一致
def uniform_interval_lsun(ddim_steps: int, n: int) -> list[int]:
    return list(range(0, ddim_steps, n))


def uniform_interval_stable(ddim_steps: int, n: int) -> list[int]:
    seq = list(range(1, ddim_steps + 1, n))
    seq[0] = 0
    return seq


def legacy_dps_opt_filename(model_key: str, ddim: int, n: int, stable_benchmark: str) -> str:
    if model_key == "bedroom":
        return "bedroom{}_cache{}_dps_opt.pth".format(ddim, n)
    if model_key == "church":
        return "church{}_cache{}_dps_opt.pth".format(ddim, n)
    if model_key == "imagenet":
        return "imageNet{}_cache{}_dps_opt.pth".format(ddim, n)
    if model_key == "stable":
        return "stable{}_cache{}_{}_dps_opt.pth".format(ddim, n, stable_benchmark)
    raise ValueError(model_key)


def load_interval_seq(path: Path):
    if not path.is_file():
        return None
    x = load_calibration_interval_seq(str(path))
    if isinstance(x, tuple):
        if len(x) == 1:
            x = x[0]
        elif len(x) >= 2:
            x = x[0]
    if isinstance(x, (list, tuple)):
        return [int(t) for t in x]
    return [int(t) for t in x]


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


def _clean_globalvar():
    try:
        import ldm.globalvar as globalvar

        globalvar.removeInput()
    except Exception:
        pass


def _save_decoded(model, latent: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        x = model.decode_first_stage(latent)
    x = torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)
    img = 255.0 * rearrange(x[0].cpu().numpy(), "c h w -> h w c")
    Image.fromarray(img.astype(np.uint8)).save(str(path))


def _restore_fp_latency(eval_root: Path, model_key: str) -> Optional[float]:
    """断点续跑时从已有 timing.json 读取 latency_fp_sec。"""
    root = eval_root / model_key
    if not root.is_dir():
        return None
    for p in sorted(root.glob("interval_*/*/timing.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            v = d.get("latency_fp_sec")
            if v is not None and float(v) > 0:
                return float(v)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def _pngs_done(out_dir: Path, n: int) -> bool:
    if n <= 0:
        return True
    for i in range(n):
        if not (out_dir / "{:05d}.png".format(i)).is_file():
            return False
    return True


def _normalize_strategies(raw: str) -> list[str]:
    out = []
    for s in raw.split(","):
        s = s.strip()
        if not s:
            continue
        if s.lower() in ("dps", "dps_opt", "legacy_dps"):
            s = STRAT_DPS
        if s not in (STRAT_UNIFORM, STRAT_DPS):
            raise ValueError("unknown strategy: {} (use uniform or hook_standard / dps)".format(s))
        out.append(s)
    if not out:
        raise ValueError("empty --strategies")
    return out


def run_sample_eval(model_key: str, argv: list[str] | None = None) -> None:
    if model_key not in MODELS:
        raise ValueError("model_key must be one of {}".format(list(MODELS.keys())))

    os.chdir(REPO)

    ap = argparse.ArgumentParser(
        description="DPS vs Uniform 采样与多 N 评估（model={}）".format(model_key)
    )
    ap.add_argument("--eval_root", type=str, default=str(REPO / "mainldm_origin_eval"))
    ap.add_argument("--calibration_dir", type=str, default=str(REPO / "calibration"))
    ap.add_argument("--ddim_steps", type=int, default=None, help="默认与 DPS_*_cali 一致（见 DDIM_DEFAULT）")
    ap.add_argument(
        "--replicate_intervals",
        type=str,
        default=DEFAULT_REPLICATE_INTERVALS.get(model_key, "2,3,4"),
        help="逗号分隔多个 N，如 2,3,4,5",
    )
    ap.add_argument(
        "--strategies",
        type=str,
        default="uniform,hook_standard",
        help="uniform + hook_standard（别名 dps→hook_standard）",
    )
    ap.add_argument("--num_samples", type=int, default=16)
    ap.add_argument("--base_seed", type=int, default=1243)
    ap.add_argument("--ddim_eta", type=float, default=0.0)
    ap.add_argument("--skip_existing", action="store_true", help="已有齐套 png 则跳过该组合")
    ap.add_argument("--no_eval", action="store_true", help="不调用 batch_eval_metrics")
    ap.add_argument("--imagenet_scale", type=float, default=1.5)
    ap.add_argument("--num_classes", type=int, default=1000)
    ap.add_argument("--stable_scale", type=float, default=7.5)
    ap.add_argument("--stable_benchmark", type=str, default="parti")
    ap.add_argument("--stable_H", type=int, default=512)
    ap.add_argument("--stable_W", type=int, default=512)
    ap.add_argument("--stable_f", type=int, default=8)
    ap.add_argument("--stable_C", type=int, default=4)
    ap.add_argument(
        "--stable_prompt_file",
        type=str,
        default=str(REPO / "mainldm/prompt/PartiPrompts.txt"),
    )
    ap.add_argument("--stable_prompt_fallback", type=str, default="a professional photograph of a landscape")
    args = ap.parse_args(argv)

    cfg_path, ckpt, kind = MODELS[model_key]
    ddim = int(args.ddim_steps if args.ddim_steps is not None else DDIM_DEFAULT[model_key])
    intervals = [int(x.strip()) for x in args.replicate_intervals.split(",") if x.strip()]
    strategies = _normalize_strategies(args.strategies)
    calib_dir = Path(args.calibration_dir).resolve()
    eval_root = Path(args.eval_root).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(args.base_seed)

    if not Path(cfg_path).is_file() or not Path(ckpt).is_file():
        print("缺少配置或权重: {} / {}".format(cfg_path, ckpt))
        sys.exit(1)

    model = load_model_from_config(cfg_path, ckpt)
    if model_key == "church" and getattr(model, "model_ema", None) is not None:
        model.model_ema.store(model.model.parameters())
        model.model_ema.copy_to(model.model)

    # --- prompts stable ---
    stable_lines: list[str] = []
    if kind == "stable":
        pfp = Path(args.stable_prompt_file).expanduser()
        if pfp.is_file():
            stable_lines = [ln.strip() for ln in pfp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not stable_lines:
            stable_lines = [args.stable_prompt_fallback]

        def prompt_at(i: int) -> str:
            return stable_lines[i % len(stable_lines)]

    # --- LSUN helpers ---
    if kind == "lsun":
        ch = model.model.diffusion_model.in_channels
        hs = model.model.diffusion_model.image_size
        shape_lat = (ch, hs, hs)

        def make_x_T(seed: int) -> torch.Tensor:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            return torch.randn(1, *shape_lat, device=device)

    # --- imagenet cond ---
    if kind == "imagenet":
        shape_lat = (3, 64, 64)

        def cond_pair(label: int):
            uc = model.get_learned_conditioning(
                {model.cond_stage_key: torch.tensor([1000], device=device)}
            )
            c = model.get_learned_conditioning(
                {model.cond_stage_key: torch.tensor([label], device=device)}
            )
            return c, uc

    if kind == "stable":
        C, H, W, f = args.stable_C, args.stable_H, args.stable_W, args.stable_f
        shape_lat = (C, H // f, W // f)

        def enc_stable(seed: int, prompt: str):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            uc = model.get_learned_conditioning(1 * [""])
            c = model.get_learned_conditioning([prompt])
            x = torch.randn(1, *shape_lat, device=device)
            return x, c, uc

    def sample_with_seq(no_cache: bool, seq: list[int], x_T, c=None, uc=None):
        model.model.reset_no_cache(no_cache)
        sp = list(seq)
        sampler = DDIMSampler(model, slow_steps=sp)
        if kind == "lsun":
            with torch.no_grad():
                z, _ = sampler.sample(
                    ddim,
                    batch_size=1,
                    shape=list(x_T.shape[1:]),
                    eta=args.ddim_eta,
                    verbose=False,
                    x_T=x_T,
                )
        elif kind == "imagenet":
            with torch.no_grad():
                z, _ = sampler.sample(
                    ddim,
                    conditioning=c,
                    batch_size=1,
                    shape=list(x_T.shape[1:]),
                    eta=args.ddim_eta,
                    verbose=False,
                    x_T=x_T,
                    unconditional_guidance_scale=args.imagenet_scale,
                    unconditional_conditioning=uc,
                )
        else:
            with torch.no_grad():
                z, _ = sampler.sample(
                    ddim,
                    conditioning=c,
                    batch_size=1,
                    shape=list(x_T.shape[1:]),
                    eta=args.ddim_eta,
                    verbose=False,
                    x_T=x_T,
                    unconditional_guidance_scale=args.stable_scale,
                    unconditional_conditioning=uc,
                )
        _clean_globalvar()
        return z

    ref_dir = eval_root / model_key / "nocache_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # FP baseline latency (full steps)
    lat_fp: float
    if args.skip_existing and _pngs_done(ref_dir, args.num_samples):
        fb = _restore_fp_latency(eval_root, model_key)
        lat_fp = fb if fb is not None else 0.0
        if lat_fp <= 0:
            print("  [warn] skip nocache_ref but no latency_fp in timing.json; speedup may be wrong")
    else:
        t0_fp = time.perf_counter()
        for i in range(args.num_samples):
            seed = args.base_seed + i * 9973
            if kind == "lsun":
                x_T = make_x_T(seed)
                z = sample_with_seq(True, list(range(ddim)), x_T)
            elif kind == "imagenet":
                label = (args.base_seed + i * 4099) % args.num_classes
                c, uc = cond_pair(label)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                x_T = torch.randn(1, *shape_lat, device=device)
                z = sample_with_seq(True, list(range(ddim)), x_T, c, uc)
            else:
                x_T, c, uc = enc_stable(seed, prompt_at(i))
                z = sample_with_seq(True, list(range(ddim)), x_T, c, uc)
            _save_decoded(model, z, ref_dir / "{:05d}.png".format(i))
        torch.cuda.synchronize()
        t_fp = time.perf_counter() - t0_fp
        lat_fp = t_fp / max(1, args.num_samples)

    for n in intervals:
        if kind == "lsun":
            uni_seq = uniform_interval_lsun(ddim, n)
        elif kind == "stable":
            uni_seq = uniform_interval_stable(ddim, n)
        else:
            uni_seq = uniform_interval_lsun(ddim, n)

        dps_path = calib_dir / legacy_dps_opt_filename(model_key, ddim, n, args.stable_benchmark)
        dps_seq = load_interval_seq(dps_path)

        for strat in strategies:
            if strat == STRAT_UNIFORM:
                seq = uni_seq
            else:
                if dps_seq is None:
                    print(
                        "  [skip] {} missing — run DPS_*_cali.py --dps_steps for this N".format(
                            dps_path
                        )
                    )
                    continue
                seq = dps_seq

            pred_dir = eval_root / model_key / "interval_{}".format(n) / strat / "pred"
            cell = eval_root / model_key / "interval_{}".format(n) / strat
            if args.skip_existing and _pngs_done(pred_dir, args.num_samples):
                print("  [skip] {} already complete".format(pred_dir))
                continue

            t0 = time.perf_counter()
            for i in range(args.num_samples):
                seed = args.base_seed + i * 9973
                if kind == "lsun":
                    x_T = make_x_T(seed)
                    z = sample_with_seq(False, seq, x_T)
                elif kind == "imagenet":
                    label = (args.base_seed + i * 4099) % args.num_classes
                    c, uc = cond_pair(label)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    x_T = torch.randn(1, *shape_lat, device=device)
                    z = sample_with_seq(False, seq, x_T, c, uc)
                else:
                    x_T, c, uc = enc_stable(seed, prompt_at(i))
                    z = sample_with_seq(False, seq, x_T, c, uc)
                _save_decoded(model, z, pred_dir / "{:05d}.png".format(i))
            torch.cuda.synchronize()
            t_run = time.perf_counter() - t0
            lat_run = t_run / max(1, args.num_samples)

            timing_path = cell / "timing.json"
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            timing_path.write_text(
                json.dumps(
                    {
                        "latency_fp_sec": float(lat_fp),
                        "latency_sec": float(lat_run),
                        "replicate_interval": n,
                        "strategy": strat,
                        "ddim_steps": ddim,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("  wrote", pred_dir)

    del model
    torch.cuda.empty_cache()

    info_path = eval_root / "sample_eval_{}_{}.json".format(model_key, ddim)
    info_path.write_text(
        json.dumps(
            {
                "model": model_key,
                "ddim_steps": ddim,
                "replicate_intervals": intervals,
                "strategies": strategies,
                "eval_root": str(eval_root),
                "calibration_dir": str(calib_dir),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Wrote", info_path)

    if args.no_eval:
        return

    rint = ",".join(str(x) for x in intervals)
    cmd = [
        sys.executable,
        str(REPO / "scripts/batch_eval_metrics.py"),
        "--eval_root",
        str(eval_root),
        "--ddim_steps",
        str(ddim),
        "--replicate_intervals",
        rint,
        "--models",
        model_key,
        "--strategies",
        ",".join(strategies),
        "--out_csv",
        str(eval_root / "eval_metrics_ddim{}.csv".format(ddim)),
        "--manifest_csv",
        str(eval_root / "eval_images_manifest.csv"),
        "--summary_md",
        str(eval_root / "eval_results_summary.md"),
        "--json_out",
        str(eval_root / "eval_results.json"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)



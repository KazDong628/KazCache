#!/usr/bin/env python
"""
Pair-wise image quality metrics for CacheQuant / DeepCache-style experiments.

Given two folders with **identical filenames** (reference vs. accelerated output):
  - PSNR ↑ (dB), SSIM ↑ — NumPy + OpenCV (same helpers as LDM `utils_image`, [0,255] RGB).
  - LPIPS ↓ — optional `pip install lpips` (AlexNet by default), inputs [-1, 1].

Speedup / latency are **not** inferred from pixels; pass `--latency_fp_sec` and `--latency_run_sec`
(mean seconds per image or per batch; same convention for both) to print Speedup and latency row.

Example:
  python scripts/eval_paired_folders.py \\
    --ref outputs/cifar100_fp_seed \\
    --pred outputs/cifar100_cache_uniform_N5 \\
    --latency_fp_sec 2.4 --latency_run_sec 0.44
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

# repo-relative imports for SSIM/PSNR helpers
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if os.path.join(_REPO_ROOT, "mainldm") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "mainldm"))

# 直接加载 utils_image，避免 ldm.image_degradation 包初始化依赖 albumentations 等
import importlib.util

_ui_path = os.path.join(
    _REPO_ROOT, "mainldm", "ldm", "modules", "image_degradation", "utils_image.py"
)
_ui_spec = importlib.util.spec_from_file_location("cq_utils_image", _ui_path)
_ui_mod = importlib.util.module_from_spec(_ui_spec)
assert _ui_spec.loader is not None
_ui_spec.loader.exec_module(_ui_mod)
calculate_psnr = _ui_mod.calculate_psnr
calculate_ssim = _ui_mod.calculate_ssim

_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _list_paired_stems(ref_dir: str, pred_dir: str):
    def collect(d):
        out = set()
        for n in os.listdir(d):
            p = os.path.join(d, n)
            if not os.path.isfile(p):
                continue
            if os.path.splitext(n)[1].lower() in _EXTS:
                out.add(n)
        return out

    a, b = collect(ref_dir), collect(pred_dir)
    common = sorted(a & b)
    if not common:
        raise SystemExit("No matching image filenames between ref and pred.")
    return common


def _load_rgb_u8(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def _try_import_lpips():
    try:
        import lpips  # type: ignore

        return lpips
    except Exception:
        return None


def _lpips_mean(
    pairs: list[tuple[str, str]], device: torch.device, batch_size: int, net: str
) -> float:
    lpips_mod = _try_import_lpips()
    if lpips_mod is None:
        return float("nan")

    loss_fn = lpips_mod.LPIPS(net=net).to(device)
    loss_fn.eval()
    scores = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        xs, ys = [], []
        for rp, pp in batch:
            a = _load_rgb_u8(rp).astype(np.float32) / 255.0
            b = _load_rgb_u8(pp).astype(np.float32) / 255.0
            xs.append(np.transpose(a, (2, 0, 1)))
            ys.append(np.transpose(b, (2, 0, 1)))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        x = x * 2.0 - 1.0
        y = y * 2.0 - 1.0
        with torch.no_grad():
            d = loss_fn(x, y).view(-1)
        scores.append(d.cpu().numpy())
    return float(np.concatenate(scores, axis=0).mean())


def resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def compute_paired_folders_metrics(
    ref_dir: str,
    pred_dir: str,
    *,
    device: str = "cuda",
    lpips_batch: int = 8,
    lpips_net: str = "alex",
    latency_fp_sec: float | None = None,
    latency_run_sec: float | None = None,
) -> dict:
    """
    Return dict with n_images, psnr_*, ssim_*, lpips_mean, and optionally latency_sec, speedup.
    """
    ref_dir = os.path.abspath(ref_dir)
    pred_dir = os.path.abspath(pred_dir)
    names = _list_paired_stems(ref_dir, pred_dir)

    psnrs, ssims = [], []
    pair_paths = []
    for n in names:
        rp = os.path.join(ref_dir, n)
        pp = os.path.join(pred_dir, n)
        im1 = _load_rgb_u8(rp)
        im2 = _load_rgb_u8(pp)
        if im1.shape != im2.shape:
            raise ValueError("Shape mismatch: %s ref %s pred %s" % (n, im1.shape, im2.shape))
        p = calculate_psnr(im1, im2)
        if not math.isfinite(p):
            p = 99.99
        psnrs.append(p)
        ssims.append(calculate_ssim(im1, im2))
        pair_paths.append((rp, pp))

    dev = resolve_device(device)
    if _try_import_lpips() is None:
        pass
    lp = _lpips_mean(pair_paths, dev, max(1, lpips_batch), lpips_net)

    out = {
        "n_images": len(names),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims)),
        "lpips_mean": lp,
    }

    if latency_fp_sec is not None and latency_run_sec is not None:
        if latency_run_sec <= 0 or latency_fp_sec <= 0:
            raise ValueError("latencies must be positive")
        out["latency_sec"] = float(latency_run_sec)
        out["speedup"] = float(latency_fp_sec) / float(latency_run_sec)
    else:
        out["latency_sec"] = None
        out["speedup"] = None

    return out


def _load_timing_json(path: str) -> tuple[float | None, float | None]:
    """Return (latency_fp_sec, latency_sec) from timing.json."""
    if not os.path.isfile(path):
        return None, None
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    fp = d.get("latency_fp_sec")
    run = d.get("latency_sec")
    if fp is None:
        fp = d.get("latency_baseline_sec")
    if run is None:
        run = d.get("latency_run_sec")
    try:
        return (float(fp) if fp is not None else None, float(run) if run is not None else None)
    except (TypeError, ValueError):
        return None, None


def main():
    p = argparse.ArgumentParser(description="Paired-folder PSNR / SSIM / LPIPS.")
    p.add_argument("--ref", type=str, required=True, help="Reference images (e.g. FP full diffusion).")
    p.add_argument("--pred", type=str, required=True, help="Images to evaluate (e.g. cached/quant).")
    p.add_argument("--device", type=str, default="cuda", help="For LPIPS (cuda or cpu).")
    p.add_argument("--lpips_batch", type=int, default=8)
    p.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])
    p.add_argument(
        "--latency_fp_sec",
        type=float,
        default=None,
        help="Mean wall time per unit (e.g. per image) for full baseline sampling.",
    )
    p.add_argument(
        "--latency_run_sec",
        type=float,
        default=None,
        help="Mean wall time for the accelerated run (same unit as --latency_fp_sec).",
    )
    p.add_argument("--json_out", type=str, default=None, help="Write metrics JSON to this path.")
    args = p.parse_args()

    try:
        out = compute_paired_folders_metrics(
            args.ref,
            args.pred,
            device=args.device,
            lpips_batch=args.lpips_batch,
            lpips_net=args.lpips_net,
            latency_fp_sec=args.latency_fp_sec,
            latency_run_sec=args.latency_run_sec,
        )
    except ValueError as e:
        raise SystemExit(str(e)) from e

    if _try_import_lpips() is None:
        print("Warning: package `lpips` not found. Install: pip install lpips  (LPIPS will be NaN)", file=sys.stderr)

    line = (
        "LPIPS↓ {lpips:.4f}  |  SSIM↑ {ssim:.4f}±{ssim_std:.4f}  |  "
        "PSNR↑ {psnr:.2f}±{psnr_std:.2f} dB  |  Speedup↑ {sp}  |  Latency↓ {lat} s"
    ).format(
        lpips=out["lpips_mean"],
        ssim=out["ssim_mean"],
        ssim_std=out["ssim_std"],
        psnr=out["psnr_mean"],
        psnr_std=out["psnr_std"],
        sp="n/a" if out["speedup"] is None else f"{out['speedup']:.3f}×",
        lat="n/a" if out["latency_sec"] is None else f"{out['latency_sec']:.4f}",
    )
    print(line)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("Wrote", args.json_out)

    print("JSON", json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

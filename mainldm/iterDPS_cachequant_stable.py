import argparse
import logging
import math
import os
import random
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

_ROOT = os.getcwd()
if os.path.basename(_ROOT) == "mainldm":
    _ROOT = os.path.dirname(_ROOT)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "mainddpm"))
sys.path.insert(0, os.path.join(_ROOT, "mainldm"))
sys.path.insert(0, os.path.join(_ROOT, "src", "taming-transformers"))

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config
from quant.utils import Fisher, seed_everything

logger = logging.getLogger(__name__)

CONFIG_PATH = os.path.join(_ROOT, "mainldm", "configs", "stable-diffusion", "v1-inference.yaml")
CKPT_PATH = os.path.join(_ROOT, "mainldm", "models", "ldm", "stable-diffusion-v1", "sd-v1-4.ckpt")


def load_model_from_config(config_path: str, ckpt_path: str, device: torch.device):
    logger.info("Loading model from %s", ckpt_path)
    config = OmegaConf.load(config_path)
    pl_sd = torch.load(ckpt_path, map_location="cpu")
    state_dict = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model


def _fisher_groups_num(num_steps: int, cache_interval: int) -> int:
    return int(math.ceil(float(num_steps) / float(cache_interval)))


def _normalize_interval_seq(interval_seq, num_steps: int):
    seq = sorted(set(int(x) for x in interval_seq if 0 <= int(x) < num_steps))
    if 0 not in seq:
        seq = [0] + seq
    return seq


def _merge_conditioning(uncond, cond):
    if isinstance(cond, dict):
        return {k: torch.cat([uncond[k], cond[k]]) for k in cond}
    if isinstance(cond, list):
        return [torch.cat([u, c]) for u, c in zip(uncond, cond)]
    return torch.cat([uncond, cond])


def _ddim_e_t_cfg(model, x, ts, cond, uc, guidance_scale: float):
    if uc is None or guidance_scale == 1.0:
        return model.apply_model(x, ts, cond)
    x_in = torch.cat([x, x])
    t_in = torch.cat([ts, ts])
    c_in = _merge_conditioning(uc, cond)
    e_t_uncond, e_t = model.apply_model(x_in, t_in, c_in).chunk(2)
    return e_t_uncond + guidance_scale * (e_t - e_t_uncond)


def _ddim_step(sampler, x, e_t, index):
    b = x.shape[0]
    device = x.device

    a_t = torch.full((b, 1, 1, 1), sampler.ddim_alphas[index], device=device)
    a_prev = torch.full((b, 1, 1, 1), sampler.ddim_alphas_prev[index], device=device)
    sigma_t = torch.full((b, 1, 1, 1), sampler.ddim_sigmas[index], device=device)
    sqrt_one_minus_at = torch.full((b, 1, 1, 1), sampler.ddim_sqrt_one_minus_alphas[index], device=device)

    x0_t = (x - sqrt_one_minus_at * e_t) / a_t.sqrt()
    dir_xt = (1.0 - a_prev - sigma_t ** 2).sqrt() * e_t
    noise = sigma_t * torch.randn_like(x)
    x_prev = a_prev.sqrt() * x0_t + dir_xt + noise
    return x0_t, x_prev


def collect_features_x0_or_xt_ldm(
    model,
    ddim_steps: int,
    batch_size: int,
    shape,
    eta: float,
    cond,
    uc,
    guidance_scale: float,
    feature_type: str = "x0",
    x_start=None,
    chain_start: int = 0,
):
    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=eta, verbose=False)

    device = next(model.parameters()).device
    img = torch.randn((batch_size, *shape), device=device) if x_start is None else x_start.to(device)

    timesteps = sampler.ddim_timesteps
    time_range = np.flip(timesteps)
    total_steps = timesteps.shape[0]

    model.model.reset_current_t()
    model.model.reset_no_cache(no_cache=True)
    model.model.set_interval(total_steps, None)

    if x_start is None and chain_start > 0:
        raise ValueError("chain_start > 0 requires x_start at the chain boundary state")
    start_c = chain_start if x_start is not None else 0

    feats = []
    with torch.no_grad():
        for c in range(start_c, total_steps):
            step = time_range[c]
            ts = torch.full((batch_size,), int(step), device=device, dtype=torch.long)
            e_t = _ddim_e_t_cfg(model, img, ts, cond, uc, guidance_scale)
            x0_t, x_prev = _ddim_step(sampler, img, e_t, total_steps - c - 1)

            if feature_type == "x0":
                feats.append(x0_t.detach())
            elif feature_type == "xt":
                feats.append(x_prev.detach())
            else:
                raise ValueError(f"Unknown feature_type: {feature_type}")

            img = x_prev

    return feats


def run_prefix_with_cache(
    model,
    ddim_steps: int,
    eta: float,
    x_start,
    prefix_end_step: int,
    cond,
    uc,
    guidance_scale: float,
):
    """Prefix rollout to chain index prefix_end_step; full UNet each step (same as global DP)."""
    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=eta, verbose=False)
    time_range = np.flip(sampler.ddim_timesteps)
    total_steps = len(time_range)

    x = x_start
    model.model.reset_current_t()
    model.model.reset_no_cache(no_cache=True)

    with torch.no_grad():
        for c, step in enumerate(time_range):
            if c >= prefix_end_step:
                break
            ts = torch.full((x.shape[0],), int(step), device=x.device, dtype=torch.long)
            e_t = _ddim_e_t_cfg(model, x, ts, cond, uc, guidance_scale)
            _, x = _ddim_step(sampler, x, e_t, total_steps - c - 1)

    return x


def load_prompt_pool(benchmark: str):
    if benchmark == "coco":
        prompt_path = os.path.join(_ROOT, "mainldm", "prompt", "MSCOCO.txt")
    elif benchmark == "parti":
        prompt_path = os.path.join(_ROOT, "mainldm", "prompt", "PartiPrompts.txt")
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def _build_conditioning(model, benchmark: str, calib_num_samples: int, batch_size: int):
    pool = load_prompt_pool(benchmark)
    n = min(calib_num_samples, len(pool))
    prompts = random.sample(pool, n)[:batch_size]
    uc = model.get_learned_conditioning(batch_size * [""])
    cond = model.get_learned_conditioning(prompts)
    return cond, uc


def get_interval_seq_iterfix(model, args):
    device = next(model.parameters()).device
    batch_size = min(args.calib_batch, args.calib_num_samples)
    shape = [args.C, args.H // args.f, args.W // args.f]

    cond_full, uc_full = _build_conditioning(model, args.benchmark, args.calib_num_samples, batch_size)
    x_full = torch.randn((batch_size, *shape), device=device)
    feats_full = collect_features_x0_or_xt_ldm(
        model=model,
        ddim_steps=args.ddim_steps,
        batch_size=batch_size,
        shape=shape,
        eta=args.ddim_eta,
        cond=cond_full,
        uc=uc_full,
        guidance_scale=args.scale,
        feature_type=args.feature_type,
        x_start=x_full,
        chain_start=0,
    )
    groups_num_full = _fisher_groups_num(len(feats_full), args.replicate_interval)
    fisher_full = Fisher(samples=[f.to(device) for f in feats_full], class_num=groups_num_full)
    interval_seq_full = _normalize_interval_seq(
        fisher_full.feature_to_interval_seq_optimal(args.replicate_interval), args.ddim_steps
    )

    budget_full = len(interval_seq_full)
    n_prefix = int(args.num_prefix_anchors)
    if not (1 <= n_prefix <= budget_full):
        raise ValueError(
            f"num_prefix_anchors must be in [1, {budget_full}], got {n_prefix}"
        )
    prefix_batch = batch_size
    cond_prefix, uc_prefix = _build_conditioning(model, args.benchmark, args.calib_num_samples, prefix_batch)

    fixed_anchors = sorted(set(int(x) for x in interval_seq_full[:n_prefix]))
    if 0 not in fixed_anchors:
        fixed_anchors = sorted(set([0] + fixed_anchors))
    fixed_anchors = fixed_anchors[:budget_full]

    iter_fix_logs = []
    max_outer_iters = int(args.max_outer_iters) if args.max_outer_iters > 0 else budget_full + 5

    prefix_end_step = fixed_anchors[-1]
    interval_seq_prefix = list(fixed_anchors)
    interval_seq_tail_local = []
    interval_seq_tail_global_all = []
    interval_seq_tail_global = []
    num_steps_tail = 0
    final_interval_seq = list(fixed_anchors)

    for outer_it in range(max_outer_iters):
        k_cut = fixed_anchors[-1]
        p_anchors = len(fixed_anchors)

        if k_cut >= args.ddim_steps - 1 or p_anchors >= budget_full:
            final_interval_seq = sorted(fixed_anchors[:budget_full])
            break

        tail_budget = max(0, budget_full - p_anchors + 1)
        if tail_budget <= 0:
            final_interval_seq = sorted(fixed_anchors[:budget_full])
            break

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        x_prefix = torch.randn((prefix_batch, *shape), device=device)
        x_k = run_prefix_with_cache(
            model=model,
            ddim_steps=args.ddim_steps,
            eta=args.ddim_eta,
            x_start=x_prefix,
            prefix_end_step=k_cut,
            cond=cond_prefix,
            uc=uc_prefix,
            guidance_scale=args.scale,
        )

        feats_tail = collect_features_x0_or_xt_ldm(
            model=model,
            ddim_steps=args.ddim_steps,
            batch_size=prefix_batch,
            shape=shape,
            eta=args.ddim_eta,
            cond=cond_prefix,
            uc=uc_prefix,
            guidance_scale=args.scale,
            feature_type=args.feature_type,
            x_start=x_k,
            chain_start=k_cut,
        )
        num_steps_tail = len(feats_tail)
        if num_steps_tail <= 0:
            final_interval_seq = sorted(fixed_anchors[:budget_full])
            break

        max_feasible = max(1, _fisher_groups_num(num_steps_tail, args.replicate_interval))
        groups_num_tail = max(1, min(tail_budget, max_feasible, num_steps_tail))

        fisher_tail = Fisher(samples=[f.to(device) for f in feats_tail], class_num=groups_num_tail)
        interval_seq_tail_local = _normalize_interval_seq(
            fisher_tail.feature_to_interval_seq_optimal(args.replicate_interval), num_steps_tail
        )
        interval_seq_tail_global_all = [k_cut + t for t in interval_seq_tail_local]
        interval_seq_tail_global = [k_cut + t for t in interval_seq_tail_local if t > 0]

        merged = sorted(set(fixed_anchors + interval_seq_tail_global))
        final_interval_seq = merged

        fixed_set = set(fixed_anchors)
        tail_candidates = [t for t in sorted(interval_seq_tail_global) if t not in fixed_set]
        new_fixes = tail_candidates[:n_prefix]

        iter_fix_logs.append(
            {
                "outer_it": int(outer_it),
                "k_cut": int(k_cut),
                "P_before": int(p_anchors),
                "fixed_before": list(fixed_anchors),
                "tail_local": list(interval_seq_tail_local),
                "tail_global": list(interval_seq_tail_global),
                "new_fixes": list(new_fixes),
                "merged_len": len(merged),
                "groups_num_tail": int(groups_num_tail),
                "tail_budget": int(tail_budget),
            }
        )

        prefix_end_step = k_cut
        interval_seq_prefix = list(fixed_anchors)

        if not new_fixes:
            break

        fixed_next = sorted(set(fixed_anchors + new_fixes))[:budget_full]
        if fixed_next == fixed_anchors:
            break
        fixed_anchors = fixed_next

    interval_seq_prefix = list(fixed_anchors)
    prefix_end_step = fixed_anchors[-1]

    return {
        "interval_seq_full": interval_seq_full,
        "budget_full": budget_full,
        "num_prefix_anchors": n_prefix,
        "interval_seq_prefix": interval_seq_prefix,
        "prefix_end_step": prefix_end_step,
        "iter_fix_logs": iter_fix_logs,
        "interval_seq_tail_local": interval_seq_tail_local,
        "interval_seq_tail_global_all": interval_seq_tail_global_all,
        "interval_seq_tail_global": interval_seq_tail_global,
        "final_interval_seq": final_interval_seq,
        "num_steps_tail": num_steps_tail,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=7.5)
    parser.add_argument("--H", type=int, default=512)
    parser.add_argument("--W", type=int, default=512)
    parser.add_argument("--C", type=int, default=4)
    parser.add_argument("--f", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234 + 9)
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--calib_num_samples", type=int, default=256)
    parser.add_argument("--calib_batch", type=int, default=8)
    parser.add_argument("--replicate_interval", type=int, default=5)
    parser.add_argument("--feature_type", type=str, default="x0", choices=["x0", "xt"])
    parser.add_argument("--benchmark", type=str, default="parti", choices=["coco", "parti"])
    parser.add_argument("--num_prefix_anchors", type=int, default=3)
    parser.add_argument("--max_outer_iters", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=[logging.FileHandler("./run.log"), logging.StreamHandler()],
    )

    device = torch.device("cuda", args.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    seed_everything(args.seed)
    random.seed(args.seed)

    model = load_model_from_config(CONFIG_PATH, CKPT_PATH, device)
    result = get_interval_seq_iterfix(model, args)

    logger.info("interval_seq_full: %s", result["interval_seq_full"])
    logger.info("budget_full: %s", result["budget_full"])
    logger.info("interval_seq_prefix: %s", result["interval_seq_prefix"])
    logger.info("iter_fix rounds: %d", len(result["iter_fix_logs"]))
    logger.info("interval_seq_tail_local: %s", result["interval_seq_tail_local"])
    logger.info("final_interval_seq: %s", result["final_interval_seq"])

    calib_dir = os.path.join(_ROOT, "calibration", f"seed{args.seed}")
    os.makedirs(calib_dir, exist_ok=True)
    save_path = os.path.join(
        calib_dir,
        (
            f"stable{args.ddim_steps}_cache{args.replicate_interval}_{args.benchmark}_"
            f"{args.feature_type}_iterfix{args.num_prefix_anchors}.pth"
        ),
    )
    torch.save(result, save_path)
    logger.info("Saved result to %s", save_path)


if __name__ == "__main__":
    main()

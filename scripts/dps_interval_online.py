# -*- coding: utf-8 -*-
"""
解析评估策略名、加载或在线计算 interval_seq（特征 hook / pred_x0 + standard | fix_dps | iter_fix_dps）。

- ``standard``：hook / pred_x0 轨迹 + ``schedule_from_trajectory``（Fisher DPS on 采样记录）。
- ``hook_fix_dps`` / ``hook_iter_fix_dps``：UNet ``output_blocks[-2]`` hook 特征轨迹 +
  ``schedule_from_trajectory``（tensor fix/iter，与 ``quant.history_aware_dps`` 一致）。
- ``x0_fix_dps`` / ``x0_iter_fix_dps``：与 ``mainldm/fixDPS_cachequant_*.py``、``iterDPS_cachequant_*.py``
  同源（手动 DDIM x0/xt + Fisher），见 ``ldm_fisher_calibration.final_interval_seq_like_scripts``；
  ``calibration/seed*/*_{x0|xt}_fixprefix|iterfix*.pth`` 仅匹配此类策略。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "mainldm", _REPO / "mainddpm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_lfc_path = _REPO / "scripts" / "ldm_fisher_calibration.py"
_lfc_spec = importlib.util.spec_from_file_location("ldm_fisher_calibration", str(_lfc_path))
_lfc_mod = importlib.util.module_from_spec(_lfc_spec)
assert _lfc_spec.loader is not None
_lfc_spec.loader.exec_module(_lfc_mod)
final_interval_seq_like_scripts = _lfc_mod.final_interval_seq_like_scripts

from ldm.models.diffusion.ddim import DDIMSampler
from quant.history_aware_dps import schedule_from_trajectory
from quant.utils import AttentionMap_add, load_calibration_interval_seq, seed_everything

# 与 batch_eval / eval_samples 子目录名一致
DEFAULT_EVAL_STRATEGIES = (
    "uniform",
    "hook_standard",
    "hook_fix_dps",
    "hook_iter_fix_dps",
    "x0_standard",
    "x0_fix_dps",
    "x0_iter_fix_dps",
)


def uniform_interval_lsun(ddim_steps: int, n: int) -> list[int]:
    return list(range(0, ddim_steps, n))


def uniform_interval_stable(ddim_steps: int, n: int) -> list[int]:
    seq = list(range(1, ddim_steps + 1, n))
    seq[0] = 0
    return seq


def legacy_calibration_path(
    model_key: str, ddim: int, n: int, dps_mode: str, stable_benchmark: str
) -> str:
    """旧版仅区分 feature+三种 mode 的文件名（不含 pred_x0）。"""
    if model_key == "bedroom":
        base = "bedroom{}_cache{}_dps_opt.pth".format(ddim, n)
    elif model_key == "church":
        base = "church{}_cache{}_dps_opt.pth".format(ddim, n)
    elif model_key == "imagenet":
        base = "imageNet{}_cache{}_dps_opt.pth".format(ddim, n)
    elif model_key == "stable":
        base = "stable{}_cache{}_{}_dps_opt.pth".format(ddim, n, stable_benchmark)
    else:
        raise ValueError(model_key)
    if dps_mode != "standard":
        base = base.replace(".pth", "_{}.pth".format(dps_mode))
    return base


def auto_calibration_path(
    model_key: str, ddim: int, n: int, strategy: str, auto_dir: Path
) -> Path:
    """在线生成后的缓存：calibration/auto/<model>_sT_nN_<strategy>.pth"""
    fn = "{}_s{}_n{}_{}.pth".format(model_key, ddim, n, strategy)
    return auto_dir / fn


def seed_calibration_path(
    model_key: str,
    ddim: int,
    n: int,
    feature_type: str,
    prefix_anchor_count: int,
    stable_benchmark: str,
    dps_mode: str,
    calib_dir: Path,
    calibration_seed: int,
) -> Path:
    """
    与 ``mainldm/fixDPS_cachequant_*.py`` / ``iterDPS_cachequant_*.py`` 写入的文件名一致：
    ``calibration/seed<seed>/...``
    """
    seed_dir = calib_dir / "seed{}".format(int(calibration_seed))
    tag = "fixprefix" if dps_mode == "fix_dps" else "iterfix"
    if model_key == "stable":
        fn = "stable{}_cache{}_{}_{}_{}{}.pth".format(
            ddim, n, stable_benchmark, feature_type, tag, prefix_anchor_count
        )
    elif model_key == "imagenet":
        fn = "imageNet{}_cache{}_{}_{}{}.pth".format(
            ddim, n, feature_type, tag, prefix_anchor_count
        )
    else:
        fn = "{}{}_cache{}_{}_{}{}.pth".format(
            model_key, ddim, n, feature_type, tag, prefix_anchor_count
        )
    return seed_dir / fn


def make_schedule_ns(
    dps_mode: str,
    prefix_anchor_count: int,
    iter_max_rounds: int,
    iter_anchors_per_round,
    fixdps_use_fisher_base: bool = False,
):
    return argparse.Namespace(
        dps_mode=dps_mode,
        prefix_anchor_count=prefix_anchor_count,
        iter_max_rounds=iter_max_rounds,
        iter_anchors_per_round=iter_anchors_per_round,
        fixdps_use_fisher_base=fixdps_use_fisher_base,
    )


def parse_strategy(strategy: str):
    """Returns (kind, dps_mode) where kind is uniform|feature|pred_x0; dps_mode may be None."""
    if strategy == "uniform":
        return ("uniform", None)
    if strategy.startswith("hook_"):
        mode = strategy[len("hook_") :]
        return ("feature", mode)
    if strategy.startswith("x0_"):
        mode = strategy[len("x0_") :]
        return ("pred_x0", mode)
    raise ValueError("未知策略: {}".format(strategy))


def _online_lsun_feature(
    model, ddim_steps: int, n: int, schedule_ns, eta: float, calib_batch: int
) -> list[int]:
    ch = model.model.diffusion_model.in_channels
    hs = model.model.diffusion_model.image_size
    shape = (ch, hs, hs)
    bs = min(max(4, calib_batch), 32)
    model.model.reset_no_cache(True)
    hooks = [
        AttentionMap_add(
            model.model.diffusion_model.output_blocks[-2],
            interval_seq=range(ddim_steps),
            end_t=ddim_steps,
        )
    ]
    sampler = DDIMSampler(model, slow_steps=range(ddim_steps))
    with torch.no_grad():
        sampler.sample(ddim_steps, batch_size=bs, shape=shape, eta=eta, verbose=False)
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    feature_maps = [maps.cuda() for maps in hooks[0].out]
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(feature_maps, n, schedule_ns)


def _online_lsun_predx0(
    model, ddim_steps: int, n: int, schedule_ns, eta: float, calib_batch: int
) -> list[int]:
    ch = model.model.diffusion_model.in_channels
    hs = model.model.diffusion_model.image_size
    shape = (ch, hs, hs)
    bs = min(max(4, calib_batch), 32)
    model.model.reset_no_cache(True)
    sampler = DDIMSampler(model)
    dps_record = {"pred_x0": []}
    with torch.no_grad():
        sampler.sample(
            ddim_steps,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            dps_record=dps_record,
        )
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(dps_record["pred_x0"], n, schedule_ns)


def _online_imagenet_feature(
    model, ddim_steps: int, n: int, schedule_ns, eta: float, scale: float, calib_batch: int
) -> list[int]:
    bs = min(max(4, calib_batch), 8)
    device = next(model.parameters()).device
    uc = model.get_learned_conditioning(
        {model.cond_stage_key: torch.tensor(bs * [1000], device=device)}
    )
    xc = torch.randint(0, 1000, (bs,), device=device)
    c = model.get_learned_conditioning({model.cond_stage_key: xc})
    shape = (3, 64, 64)
    model.model.reset_no_cache(True)
    hooks = [
        AttentionMap_add(
            model.model.diffusion_model.output_blocks[-2],
            interval_seq=range(ddim_steps),
            end_t=ddim_steps,
        )
    ]
    sampler = DDIMSampler(model, slow_steps=range(ddim_steps))
    with torch.no_grad():
        sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
        )
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    feature_maps = [maps.cuda() for maps in hooks[0].out]
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(feature_maps, n, schedule_ns)


def _online_imagenet_predx0(
    model, ddim_steps: int, n: int, schedule_ns, eta: float, scale: float, calib_batch: int
) -> list[int]:
    bs = min(max(4, calib_batch), 8)
    device = next(model.parameters()).device
    uc = model.get_learned_conditioning(
        {model.cond_stage_key: torch.tensor(bs * [1000], device=device)}
    )
    xc = torch.randint(0, 1000, (bs,), device=device)
    c = model.get_learned_conditioning({model.cond_stage_key: xc})
    shape = (3, 64, 64)
    model.model.reset_no_cache(True)
    sampler = DDIMSampler(model)
    dps_record = {"pred_x0": []}
    with torch.no_grad():
        sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
            dps_record=dps_record,
        )
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(dps_record["pred_x0"], n, schedule_ns)


def _load_stable_prompts(batch_size: int, prompt_single: str, prompt_file: str | None) -> list[str]:
    if prompt_file and Path(prompt_file).is_file():
        lines = Path(prompt_file).read_text(encoding="utf-8", errors="ignore").splitlines()
        out = [ln.strip() for ln in lines if ln.strip()]
        if len(out) >= batch_size:
            return out[:batch_size]
    return [prompt_single] * batch_size


def _online_stable_feature(
    model,
    ddim_steps: int,
    n: int,
    schedule_ns,
    eta: float,
    scale: float,
    C: int,
    H: int,
    W: int,
    f: int,
    calib_batch: int,
    prompt_single: str,
    prompt_file: str | None,
) -> list[int]:
    bs = min(max(4, calib_batch), 8)
    prompts = _load_stable_prompts(bs, prompt_single, prompt_file)
    uc = model.get_learned_conditioning(bs * [""])
    c = model.get_learned_conditioning(prompts)
    shape = (C, H // f, W // f)
    model.model.reset_no_cache(True)
    hooks = [
        AttentionMap_add(
            model.model.diffusion_model.output_blocks[-2],
            interval_seq=range(ddim_steps + 1),
            end_t=ddim_steps + 1,
        )
    ]
    sampler = DDIMSampler(model)
    with torch.no_grad():
        sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
        )
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    feature_maps = [maps.cuda() for maps in hooks[0].out]
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(feature_maps, n, schedule_ns)


def _online_stable_predx0(
    model,
    ddim_steps: int,
    n: int,
    schedule_ns,
    eta: float,
    scale: float,
    C: int,
    H: int,
    W: int,
    f: int,
    calib_batch: int,
    prompt_single: str,
    prompt_file: str | None,
) -> list[int]:
    bs = min(max(4, calib_batch), 8)
    prompts = _load_stable_prompts(bs, prompt_single, prompt_file)
    uc = model.get_learned_conditioning(bs * [""])
    c = model.get_learned_conditioning(prompts)
    shape = (C, H // f, W // f)
    model.model.reset_no_cache(True)
    sampler = DDIMSampler(model)
    dps_record = {"pred_x0": []}
    with torch.no_grad():
        sampler.sample(
            ddim_steps,
            conditioning=c,
            batch_size=bs,
            shape=shape,
            eta=eta,
            verbose=False,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=uc,
            dps_record=dps_record,
        )
    import ldm.globalvar as globalvar

    globalvar.removeInput()
    torch.cuda.empty_cache()
    return schedule_from_trajectory(dps_record["pred_x0"], n, schedule_ns)


def _online_tensor_fix_iter(
    model,
    *,
    kind: str,
    raw_mode: str,
    ddim_steps: int,
    n: int,
    prefix_anchor_count: int,
    iter_max_rounds: int,
    iter_anchors_per_round,
    fixdps_use_fisher_base: bool,
    ddim_eta: float,
    imagenet_scale: float,
    stable_scale: float,
    stable_C: int,
    stable_H: int,
    stable_W: int,
    stable_f: int,
    stable_prompt: str,
    stable_prompt_file: str | None,
    calib_batch: int,
) -> list[int]:
    """``fix_dps`` / ``iter_fix_dps`` + hook 特征轨迹：与 ``hook_standard`` 相同采集，再 tensor fix/iter DPS。"""
    assert raw_mode in ("fix_dps", "iter_fix_dps")
    schedule_ns = make_schedule_ns(
        raw_mode,
        prefix_anchor_count,
        iter_max_rounds,
        iter_anchors_per_round,
        fixdps_use_fisher_base=fixdps_use_fisher_base,
    )
    if kind == "lsun":
        return _online_lsun_feature(model, ddim_steps, n, schedule_ns, ddim_eta, calib_batch)
    if kind == "imagenet":
        return _online_imagenet_feature(
            model, ddim_steps, n, schedule_ns, ddim_eta, imagenet_scale, calib_batch
        )
    if kind == "stable":
        return _online_stable_feature(
            model,
            ddim_steps,
            n,
            schedule_ns,
            ddim_eta,
            stable_scale,
            stable_C,
            stable_H,
            stable_W,
            stable_f,
            calib_batch,
            stable_prompt,
            stable_prompt_file,
        )
    raise ValueError(kind)


def calibration_cache_exists(
    *,
    model_key: str,
    strategy: str,
    ddim_steps: int,
    n: int,
    calib_dir: Path,
    auto_calib_dir: Path,
    stable_benchmark: str,
    prefix_anchor_count: int = 3,
    calibration_seed: int | None = None,
    calib_feature_type: str = "x0",
) -> bool:
    """
    是否与 resolve_interval_seq 一致：uniform 无需文件；
    优先 auto/*.pth；fix/iter 且 x0_* 可命中 ``calibration/seed*/`` 下 fixprefix/iterfix（x0/xt 离线标定）；
    hook_* 的 fix/iter 不使用 seed 目录（与 x0 文件名冲突）；feature 还可命中旧版 legacy。
    """
    traj_kind, raw_mode = parse_strategy(strategy)
    if traj_kind == "uniform":
        return True
    auto_path = auto_calibration_path(model_key, ddim_steps, n, strategy, auto_calib_dir)
    if auto_path.is_file():
        return True
    if (
        raw_mode in ("fix_dps", "iter_fix_dps")
        and calibration_seed is not None
        and traj_kind == "pred_x0"
    ):
        seed_path = seed_calibration_path(
            model_key,
            ddim_steps,
            n,
            calib_feature_type,
            prefix_anchor_count,
            stable_benchmark,
            raw_mode,
            calib_dir,
            calibration_seed,
        )
        if seed_path.is_file():
            return True
    if traj_kind == "feature":
        leg = calib_dir / legacy_calibration_path(model_key, ddim_steps, n, raw_mode, stable_benchmark)
        if leg.is_file():
            return True
    return False


def resolve_interval_seq(
    model,
    *,
    model_key: str,
    kind: str,
    strategy: str,
    ddim_steps: int,
    n: int,
    calib_dir: Path,
    auto_calib_dir: Path,
    stable_benchmark: str,
    save_online: bool,
    # run args bundle
    ddim_eta: float,
    imagenet_scale: float,
    stable_scale: float,
    stable_C: int,
    stable_H: int,
    stable_W: int,
    stable_f: int,
    stable_prompt: str,
    stable_prompt_file: str | None,
    calib_batch: int,
    prefix_anchor_count: int,
    iter_max_rounds: int,
    iter_anchors_per_round,
    fixdps_use_fisher_base: bool = False,
    calibration_seed: int | None = None,
    calib_feature_type: str = "x0",
    num_classes: int = 1000,
    stable_calib_num_samples: int = 256,
) -> list[int]:
    traj_kind, raw_mode = parse_strategy(strategy)
    if traj_kind == "uniform":
        if model_key == "stable":
            return uniform_interval_stable(ddim_steps, n)
        return uniform_interval_lsun(ddim_steps, n)

    assert raw_mode in ("standard", "fix_dps", "iter_fix_dps")
    schedule_ns = None
    if raw_mode == "standard":
        schedule_ns = make_schedule_ns(
            "standard",
            prefix_anchor_count,
            iter_max_rounds,
            iter_anchors_per_round,
            fixdps_use_fisher_base=fixdps_use_fisher_base,
        )

    # 1) 自动缓存（上次在线生成）
    auto_path = auto_calibration_path(model_key, ddim_steps, n, strategy, auto_calib_dir)
    if auto_path.is_file():
        return load_calibration_interval_seq(str(auto_path))

    # 2) 离线标定：仅 x0_* fix/iter 命中 mainldm 写入的 calibration/seed*/…x0|xt…fixprefix|iterfix*.pth
    if (
        raw_mode in ("fix_dps", "iter_fix_dps")
        and calibration_seed is not None
        and traj_kind == "pred_x0"
    ):
        seed_path = seed_calibration_path(
            model_key,
            ddim_steps,
            n,
            calib_feature_type,
            prefix_anchor_count,
            stable_benchmark,
            raw_mode,
            calib_dir,
            calibration_seed,
        )
        if seed_path.is_file():
            print("  [calib seed] {}".format(seed_path))
            return load_calibration_interval_seq(str(seed_path))

    # 3) 旧版文件名（仅 hook_* 的 feature 轨迹与官方 cali 一致时可命中）
    if traj_kind == "feature":
        leg = calib_dir / legacy_calibration_path(model_key, ddim_steps, n, raw_mode, stable_benchmark)
        if leg.is_file():
            return load_calibration_interval_seq(str(leg))

    # 4) 在线计算
    print(
        "  [online] {} interval={} strat={} ({}/{})".format(
            model_key, n, strategy, traj_kind, raw_mode
        )
    )
    if raw_mode in ("fix_dps", "iter_fix_dps"):
        if calibration_seed is None:
            raise ValueError("fix_dps/iter_fix_dps 需要 calibration_seed（评估中由 --base_seed 或 --calibration_seed 提供）")
        if traj_kind == "feature":
            seed_everything(calibration_seed)
            seq = _online_tensor_fix_iter(
                model,
                kind=kind,
                raw_mode=raw_mode,
                ddim_steps=ddim_steps,
                n=n,
                prefix_anchor_count=prefix_anchor_count,
                iter_max_rounds=iter_max_rounds,
                iter_anchors_per_round=iter_anchors_per_round,
                fixdps_use_fisher_base=fixdps_use_fisher_base,
                ddim_eta=ddim_eta,
                imagenet_scale=imagenet_scale,
                stable_scale=stable_scale,
                stable_C=stable_C,
                stable_H=stable_H,
                stable_W=stable_W,
                stable_f=stable_f,
                stable_prompt=stable_prompt,
                stable_prompt_file=stable_prompt_file,
                calib_batch=calib_batch,
            )
        else:
            seq = final_interval_seq_like_scripts(
                model,
                model_key=model_key,
                kind=kind,
                raw_mode=raw_mode,
                ddim_steps=ddim_steps,
                replicate_interval=n,
                ddim_eta=ddim_eta,
                calib_batch=calib_batch,
                calibration_seed=calibration_seed,
                calib_feature_type=calib_feature_type,
                prefix_anchor_count=prefix_anchor_count,
                iter_max_rounds=iter_max_rounds,
                imagenet_scale=imagenet_scale,
                num_classes=num_classes,
                stable_scale=stable_scale,
                stable_C=stable_C,
                stable_H=stable_H,
                stable_W=stable_W,
                stable_f=stable_f,
                stable_benchmark=stable_benchmark,
                stable_calib_num_samples=stable_calib_num_samples,
            )
    elif raw_mode == "standard":
        assert schedule_ns is not None
        if kind == "lsun":
            if traj_kind == "feature":
                seq = _online_lsun_feature(model, ddim_steps, n, schedule_ns, ddim_eta, calib_batch)
            else:
                seq = _online_lsun_predx0(model, ddim_steps, n, schedule_ns, ddim_eta, calib_batch)
        elif kind == "imagenet":
            if traj_kind == "feature":
                seq = _online_imagenet_feature(
                    model, ddim_steps, n, schedule_ns, ddim_eta, imagenet_scale, calib_batch
                )
            else:
                seq = _online_imagenet_predx0(
                    model, ddim_steps, n, schedule_ns, ddim_eta, imagenet_scale, calib_batch
                )
        elif kind == "stable":
            if traj_kind == "feature":
                seq = _online_stable_feature(
                    model,
                    ddim_steps,
                    n,
                    schedule_ns,
                    ddim_eta,
                    stable_scale,
                    stable_C,
                    stable_H,
                    stable_W,
                    stable_f,
                    calib_batch,
                    stable_prompt,
                    stable_prompt_file,
                )
            else:
                seq = _online_stable_predx0(
                    model,
                    ddim_steps,
                    n,
                    schedule_ns,
                    ddim_eta,
                    stable_scale,
                    stable_C,
                    stable_H,
                    stable_W,
                    stable_f,
                    calib_batch,
                    stable_prompt,
                    stable_prompt_file,
                )
        else:
            raise ValueError(kind)
    else:
        raise ValueError(raw_mode)

    if save_online:
        auto_calib_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"interval_seq": seq}, str(auto_path))
        print("  [saved] {}".format(auto_path))

    return seq

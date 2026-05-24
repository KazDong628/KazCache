# -*- coding: utf-8 -*-
"""
与 ``mainldm/fixDPS_cachequant_*.py``、``iterDPS_cachequant_*.py`` 完全相同的
``final_interval_seq`` 求解：直接 ``importlib`` 加载对应模块并调用
``get_interval_seq_fixprefix`` / ``get_interval_seq_iterfix``。

说明：独立脚本基于手动 DDIM 链路上的 FisherDP（x0/xt 特征），与
``quant/history_aware_dps.schedule_from_trajectory``（hook / pred_x0 张量 DP）不同；
评估时 fixDPS / iterFixDPS 应走本模块以保证与离线标定一致。
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "mainldm", _REPO / "mainddpm", _REPO / "src" / "taming-transformers"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from quant.utils import seed_everything

_MODULE_CACHE: dict[str, object] = {}

_FIX_MODULE = {
    "bedroom": "fixDPS_cachequant_bedroom",
    "church": "fixDPS_cachequant_church",
    "imagenet": "fixDPS_cachequant_imagenet",
    "stable": "fixDPS_cachequant_stable",
}

_ITER_MODULE = {
    "bedroom": "iterDPS_cachequant_bedroom",
    "church": "iterDPS_cachequant_church",
    "imagenet": "iterDPS_cachequant_imagenet",
    "stable": "iterDPS_cachequant_stable",
}


def _load_mainldm_module(stem: str):
    if stem in _MODULE_CACHE:
        return _MODULE_CACHE[stem]
    path = _REPO / "mainldm" / "{}.py".format(stem)
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(stem, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(stem)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODULE_CACHE[stem] = mod
    return mod


def final_interval_seq_like_scripts(
    model,
    *,
    model_key: str,
    kind: str,
    raw_mode: str,
    ddim_steps: int,
    replicate_interval: int,
    ddim_eta: float,
    calib_batch: int,
    calibration_seed: int,
    calib_feature_type: str,
    prefix_anchor_count: int,
    iter_max_rounds: int,
    imagenet_scale: float,
    num_classes: int,
    stable_scale: float,
    stable_C: int,
    stable_H: int,
    stable_W: int,
    stable_f: int,
    stable_benchmark: str,
    stable_calib_num_samples: int,
) -> list[int]:
    """
    ``raw_mode``: ``fix_dps`` | ``iter_fix_dps``。
    返回与对应 ``mainldm`` 脚本 ``result['final_interval_seq']`` 一致的整数索引列表。
    """
    if raw_mode not in ("fix_dps", "iter_fix_dps"):
        raise ValueError(raw_mode)
    if model_key not in _FIX_MODULE:
        raise ValueError("unsupported model_key: {}".format(model_key))

    seed_everything(calibration_seed)
    random.seed(calibration_seed)
    torch.manual_seed(calibration_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(calibration_seed)

    stem = _FIX_MODULE[model_key] if raw_mode == "fix_dps" else _ITER_MODULE[model_key]
    mod = _load_mainldm_module(stem)
    fn = (
        mod.get_interval_seq_fixprefix
        if raw_mode == "fix_dps"
        else mod.get_interval_seq_iterfix
    )

    ns = argparse.Namespace(
        calib_batch=calib_batch,
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        seed=calibration_seed,
        replicate_interval=replicate_interval,
        feature_type=calib_feature_type,
        num_prefix_anchors=prefix_anchor_count,
    )
    if raw_mode == "iter_fix_dps":
        # 与 iterDPS 脚本一致：0 表示自动 budget_full+5
        ns.max_outer_iters = int(iter_max_rounds)

    if kind == "lsun":
        pass
    elif kind == "imagenet":
        ns.num_classes = int(num_classes)
        ns.scale = float(imagenet_scale)
        ns.local_rank = 0
    elif kind == "stable":
        ns.scale = float(stable_scale)
        ns.H = int(stable_H)
        ns.W = int(stable_W)
        ns.C = int(stable_C)
        ns.f = int(stable_f)
        ns.benchmark = str(stable_benchmark)
        ns.calib_num_samples = int(stable_calib_num_samples)
        ns.local_rank = 0
    else:
        raise ValueError(kind)

    out = fn(model, ns)
    seq = out["final_interval_seq"]
    return [int(x) for x in seq]

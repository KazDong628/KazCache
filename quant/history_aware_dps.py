"""
History-aware DPS (fixDPS / iterFixDPS) built on ``history_aware_scheduler``:

- Global anchor budget ``num_anchors ≈ ceil(T / replicate_interval)`` (same as Fisher class count).
- Base plan: tensor segment-DPS on stacked trajectory features (optional: Fisher anchors via
  ``args.fixdps_use_fisher_base``).
- Tail: tensor DPS on the suffix of the **same** calibration trajectory (proxy); identical to the
  legacy ``merge_prefix_tail`` assumption until a sampler supplies true prefix-conditioned features.

``standard`` mode remains ``fisher_dps_interval_seq`` (unchanged).
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

import torch

from quant.history_aware_scheduler import (
    get_interval_seq_fixprefix,
    get_interval_seq_iterfix,
    proxy_tail_from_full_tensor,
)
from quant.utils import Fisher, fisher_dps_interval_seq


def _to_int_list(seq):
    return [int(x) for x in seq]


def _groups_num(T, base_interval):
    g = T / base_interval
    if g - int(g) > 0:
        g = int(g) + 1
    return max(1, int(g))


def trajectory_list_to_tensor(full_samples: Sequence) -> torch.Tensor:
    """Stack per-step tensors to [T, ...] for segment-DPS (flatten if shapes differ)."""
    if not full_samples:
        return torch.empty(0)
    first = full_samples[0]
    if all(
        getattr(s, "shape", None) is not None and s.shape == first.shape for s in full_samples
    ):
        return torch.stack([s.detach().float() for s in full_samples], dim=0)
    return torch.stack([s.detach().float().reshape(-1) for s in full_samples], dim=0)


def merge_prefix_tail(prefix_anchors, full_samples, base_interval):
    """
    Legacy Fisher tail DP + merge (fallback). ``prefix_anchors`` are fixed global indices.
    """
    T = len(full_samples)
    prefix_anchors = sorted(set(_to_int_list(prefix_anchors)))
    if not prefix_anchors:
        return fisher_dps_interval_seq(full_samples, base_interval)
    last_p = max(prefix_anchors)
    if last_p >= T - 1:
        return prefix_anchors
    cut_idx = last_p + 1
    tail_samples = full_samples[cut_idx:]
    if len(tail_samples) == 0:
        return prefix_anchors
    G_full = _groups_num(T, base_interval)
    groups_tail = max(1, G_full - len(prefix_anchors))
    fisher = Fisher(samples=tail_samples, class_num=groups_tail)
    tail_seq = fisher.feature_to_interval_seq_optimal(base_interval)
    tail_global = [cut_idx + int(x) for x in tail_seq]
    return sorted(set(prefix_anchors + tail_global))


def _legacy_fix_dps_interval_seq(full_samples, base_interval, prefix_anchor_count):
    seq_full = fisher_dps_interval_seq(full_samples, base_interval)
    anchors_all = sorted(set(_to_int_list(seq_full)))
    p = min(prefix_anchor_count, len(anchors_all))
    prefix_anchors = anchors_all[:p]
    return merge_prefix_tail(prefix_anchors, full_samples, base_interval)


def _legacy_iter_fix_dps_interval_seq(
    full_samples,
    base_interval,
    prefix_anchor_count,
    max_iters=8,
    anchors_per_round=None,
):
    if anchors_per_round is None:
        anchors_per_round = max(1, prefix_anchor_count // 2)

    seq_full = fisher_dps_interval_seq(full_samples, base_interval)
    anchors_all = sorted(set(_to_int_list(seq_full)))
    p = min(prefix_anchor_count, len(anchors_all))
    P = anchors_all[:p]
    T = len(full_samples)

    for _ in range(max_iters):
        if not P:
            cut_idx = 0
        else:
            cut_idx = max(P) + 1
        if cut_idx >= T:
            break
        tail_samples = full_samples[cut_idx:]
        if len(tail_samples) == 0:
            break
        G_full = _groups_num(T, base_interval)
        groups_tail = max(1, G_full - len(P))
        fisher = Fisher(samples=tail_samples, class_num=groups_tail)
        tail_seq = fisher.feature_to_interval_seq_optimal(base_interval)
        tail_global = sorted(set(cut_idx + int(x) for x in tail_seq))
        new = [a for a in tail_global if a not in P]
        if not new:
            break
        take = new[:anchors_per_round]
        P = sorted(set(P + take))

    return merge_prefix_tail(P, full_samples, base_interval)


def fix_dps_interval_seq(
    full_samples,
    base_interval,
    prefix_anchor_count,
    *,
    base_schedule: Optional[Sequence[int]] = None,
    fallback_legacy: bool = True,
) -> List[int]:
    """
    Fixed-prefix tail DPS: tensor global plan + prefix from first ``prefix_anchor_count`` anchors,
    tail re-optimized on stacked suffix (proxy).

    ``base_schedule``: optional precomputed anchor indices (e.g. Fisher global plan). If ``None``,
    uses tensor ``dps_schedule`` on the full stacked trajectory.
    """
    T = len(full_samples)
    if T == 0:
        return []
    if prefix_anchor_count <= 0:
        return fisher_dps_interval_seq(full_samples, base_interval)

    feat = trajectory_list_to_tensor(full_samples)
    num_anchors = _groups_num(T, base_interval)
    p = min(prefix_anchor_count, num_anchors)
    if p < 1:
        return fisher_dps_interval_seq(full_samples, base_interval)

    tail_fn = proxy_tail_from_full_tensor(feat)
    try:
        res = get_interval_seq_fixprefix(
            full_features=feat,
            num_anchors=num_anchors,
            prefix_len=p,
            tail_feature_fn=tail_fn,
            base_schedule=base_schedule,
        )
        return [int(x) for x in res.schedule]
    except (ValueError, RuntimeError) as e:
        if not fallback_legacy:
            raise
        warnings.warn(
            "fixDPS tensor scheduler failed ({}); using legacy Fisher tail merge.".format(e),
            RuntimeWarning,
            stacklevel=2,
        )
        return _legacy_fix_dps_interval_seq(full_samples, base_interval, prefix_anchor_count)


def iter_fix_dps_interval_seq(
    full_samples,
    base_interval,
    prefix_anchor_count,
    max_iters=8,
    anchors_per_round=None,
    *,
    base_schedule: Optional[Sequence[int]] = None,
    fallback_legacy: bool = True,
) -> List[int]:
    if anchors_per_round is None:
        anchors_per_round = max(1, prefix_anchor_count // 2)

    T = len(full_samples)
    if T == 0:
        return []
    if prefix_anchor_count <= 0:
        return fisher_dps_interval_seq(full_samples, base_interval)

    feat = trajectory_list_to_tensor(full_samples)
    num_anchors = _groups_num(T, base_interval)
    init_p = min(prefix_anchor_count, num_anchors)
    if init_p < 1:
        return fisher_dps_interval_seq(full_samples, base_interval)

    tail_fn = proxy_tail_from_full_tensor(feat)
    try:
        res = get_interval_seq_iterfix(
            full_features=feat,
            num_anchors=num_anchors,
            init_prefix_len=init_p,
            tail_feature_fn=tail_fn,
            base_schedule=base_schedule,
            anchors_per_iter=anchors_per_round,
            max_outer_iters=max_iters,
        )
        return [int(x) for x in res.schedule]
    except (ValueError, RuntimeError) as e:
        if not fallback_legacy:
            raise
        warnings.warn(
            "iterFixDPS tensor scheduler failed ({}); using legacy Fisher tail merge.".format(e),
            RuntimeWarning,
            stacklevel=2,
        )
        return _legacy_iter_fix_dps_interval_seq(
            full_samples,
            base_interval,
            prefix_anchor_count,
            max_iters=max_iters,
            anchors_per_round=anchors_per_round,
        )


def schedule_from_trajectory(full_samples, base_interval, args):
    """
    Dispatch by ``args.dps_mode``: standard | fix_dps | iter_fix_dps.

    Optional ``args.fixdps_use_fisher_base`` (default False): use Fisher global anchors as
    ``base_schedule`` for fix/iter tensor tail steps (closer to old behavior).
    """
    mode = getattr(args, "dps_mode", "standard")
    use_fisher_base = bool(getattr(args, "fixdps_use_fisher_base", False))
    fisher_base: Optional[List[int]] = None
    if use_fisher_base and mode in ("fix_dps", "iter_fix_dps"):
        fisher_base = list(fisher_dps_interval_seq(full_samples, base_interval))

    if mode == "fix_dps":
        return fix_dps_interval_seq(
            full_samples,
            base_interval,
            getattr(args, "prefix_anchor_count", 3),
            base_schedule=fisher_base,
        )
    if mode == "iter_fix_dps":
        return iter_fix_dps_interval_seq(
            full_samples,
            base_interval,
            getattr(args, "prefix_anchor_count", 3),
            max_iters=getattr(args, "iter_max_rounds", 8),
            anchors_per_round=getattr(args, "iter_anchors_per_round", None),
            base_schedule=fisher_base,
        )
    return fisher_dps_interval_seq(full_samples, base_interval)

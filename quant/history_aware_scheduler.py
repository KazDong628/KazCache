"""
Tensor-space segment DP (DPS) + fixed-prefix / iterative tail schedules.

Compatible with CacheQuant ``replicate_interval`` budget via ``num_anchors ≈ ceil(T / interval)``.
Tail features default to a **proxy** suffix of the same calibration trajectory (no second rollout);
swap ``tail_feature_fn`` for true prefix-conditioned rollouts if wired in the sampler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

Tensor = torch.Tensor


def sorted_unique(xs: Sequence[int]) -> List[int]:
    return sorted(set(int(x) for x in xs))


def trim_anchors_to_budget(anchors: List[int], budget: int) -> List[int]:
    """
    If |anchors| > budget, keep a **time-spread** subset (uniform along sorted indices),
    not the first budget smallest timesteps.
    """
    u = sorted_unique(anchors)
    if budget <= 0:
        return []
    if len(u) <= budget:
        return u
    pos = np.linspace(0, len(u) - 1, num=budget)
    out = [u[int(round(p))] for p in pos]
    return sorted_unique(out)


def mean_l1_distance(a: Tensor, b: Tensor) -> Tensor:
    return (a - b).abs().mean()


def precompute_segment_cost(
    features: Tensor,
    distance_fn: Callable[[Tensor, Tensor], Tensor] = mean_l1_distance,
) -> Tensor:
    """
    D(i, j) = sum_{t=i+1}^{j} d(F_i, F_t), 0 <= i <= j < T.
    """
    if features.ndim < 1:
        raise ValueError("features must have shape [T, ...].")

    T = features.shape[0]
    cost = torch.zeros((T, T), dtype=torch.float64, device=features.device)

    for i in range(T):
        acc = torch.zeros((), dtype=torch.float64, device=features.device)
        for j in range(i + 1, T):
            acc = acc + distance_fn(features[i], features[j]).to(torch.float64)
            cost[i, j] = acc

    return cost


def dps_schedule(
    features: Tensor,
    num_anchors: int,
    distance_fn: Callable[[Tensor, Tensor], Tensor] = mean_l1_distance,
) -> List[int]:
    """
    Select ``num_anchors`` anchor indices on ``F_0..F_{T-1}`` minimizing summed segment costs.
    Timestep 0 is always an anchor when num_anchors < T.
    """
    T = int(features.shape[0])
    if T <= 0:
        raise ValueError("empty feature sequence.")
    if num_anchors <= 0:
        raise ValueError("num_anchors must be positive.")
    if num_anchors >= T:
        return list(range(T))

    num_anchors = int(num_anchors)
    cost = precompute_segment_cost(features, distance_fn)

    inf = torch.tensor(float("inf"), dtype=torch.float64, device=features.device)
    dp = torch.full((num_anchors + 1, T), inf, dtype=torch.float64, device=features.device)
    prev = torch.full((num_anchors + 1, T), -1, dtype=torch.long, device=features.device)

    for t in range(T):
        dp[1, t] = cost[0, t]

    for k in range(2, num_anchors + 1):
        for t in range(k - 1, T):
            best_val = inf
            best_u = -1

            for u in range(k - 1, t + 1):
                val = dp[k - 1, u - 1] + cost[u, t]
                if val < best_val:
                    best_val = val
                    best_u = u

            dp[k, t] = best_val
            prev[k, t] = best_u

    anchors: List[int] = []
    t = T - 1
    k = num_anchors

    while k >= 2:
        u = int(prev[k, t].item())
        if u < 0:
            raise RuntimeError("DPS backtracking failed.")
        anchors.append(u)
        t = u - 1
        k -= 1

    anchors.append(0)
    return sorted_unique(anchors)


def uniform_schedule(T: int, interval: int) -> List[int]:
    if T <= 0:
        raise ValueError("T must be positive.")
    if interval <= 0:
        raise ValueError("interval must be positive.")

    anchors = list(range(0, T, interval))
    if 0 not in anchors:
        anchors.insert(0, 0)
    return anchors


@dataclass
class FixPrefixResult:
    schedule: List[int]
    base_schedule: List[int]
    prefix: List[int]
    tail_schedule_local: List[int]
    tail_schedule_global: List[int]
    cut_idx: int
    tail_budget: int
    logs: Dict = field(default_factory=dict)


@dataclass
class IterFixResult:
    schedule: List[int]
    base_schedule: List[int]
    final_prefix: List[int]
    iterations: List[Dict]
    logs: Dict = field(default_factory=dict)


TailFeatureFn = Callable[[Sequence[int]], Tensor]


def get_interval_seq_fixprefix(
    full_features: Tensor,
    num_anchors: int,
    prefix_len: int,
    tail_feature_fn: TailFeatureFn,
    distance_fn: Callable[[Tensor, Tensor], Tensor] = mean_l1_distance,
    base_schedule: Optional[Sequence[int]] = None,
) -> FixPrefixResult:
    T = int(full_features.shape[0])
    if num_anchors <= 0:
        raise ValueError("num_anchors must be positive.")
    if prefix_len <= 0:
        raise ValueError("prefix_len must be positive.")
    if prefix_len > num_anchors:
        raise ValueError("prefix_len cannot be larger than num_anchors.")

    if base_schedule is None:
        base = dps_schedule(full_features, num_anchors, distance_fn)
    else:
        base = sorted_unique(base_schedule)

    if len(base) < prefix_len:
        raise ValueError("base_schedule is shorter than prefix_len.")

    prefix = sorted_unique(base[:prefix_len])
    if prefix[0] != 0:
        prefix = sorted_unique([0] + prefix)

    cut_idx = prefix[-1]
    if cut_idx >= T:
        raise ValueError("cut_idx out of range.")

    tail_budget = num_anchors - len(prefix) + 1
    if tail_budget <= 0:
        raise ValueError("invalid tail_budget.")

    tail_features = tail_feature_fn(prefix)
    expected_tail_len = T - cut_idx
    if int(tail_features.shape[0]) != expected_tail_len:
        raise ValueError(
            "tail_feature_fn(prefix) should return {} tail features, "
            "but got {}.".format(expected_tail_len, tail_features.shape[0])
        )

    tb = min(tail_budget, max(1, tail_features.shape[0]))
    tail_local = dps_schedule(tail_features, tb, distance_fn)

    tail_global = [cut_idx + tau for tau in tail_local if tau > 0]
    final_schedule = trim_anchors_to_budget(sorted_unique(prefix + tail_global), num_anchors)

    return FixPrefixResult(
        schedule=final_schedule,
        base_schedule=base,
        prefix=prefix,
        tail_schedule_local=tail_local,
        tail_schedule_global=tail_global,
        cut_idx=cut_idx,
        tail_budget=tail_budget,
        logs={
            "T": T,
            "num_anchors": num_anchors,
            "prefix_len": prefix_len,
        },
    )


def get_interval_seq_iterfix(
    full_features: Tensor,
    num_anchors: int,
    init_prefix_len: int,
    tail_feature_fn: TailFeatureFn,
    distance_fn: Callable[[Tensor, Tensor], Tensor] = mean_l1_distance,
    base_schedule: Optional[Sequence[int]] = None,
    anchors_per_iter: Optional[int] = None,
    max_outer_iters: int = 5,
) -> IterFixResult:
    T = int(full_features.shape[0])
    if num_anchors <= 0:
        raise ValueError("num_anchors must be positive.")
    if init_prefix_len <= 0:
        raise ValueError("init_prefix_len must be positive.")
    if init_prefix_len > num_anchors:
        raise ValueError("init_prefix_len cannot be larger than num_anchors.")
    if max_outer_iters <= 0:
        raise ValueError("max_outer_iters must be positive.")

    if anchors_per_iter is None:
        anchors_per_iter = init_prefix_len
    if anchors_per_iter <= 0:
        raise ValueError("anchors_per_iter must be positive.")

    if base_schedule is None:
        base = dps_schedule(full_features, num_anchors, distance_fn)
    else:
        base = sorted_unique(base_schedule)

    if len(base) < init_prefix_len:
        raise ValueError("base_schedule is shorter than init_prefix_len.")

    prefix = sorted_unique(base[:init_prefix_len])
    if prefix[0] != 0:
        prefix = sorted_unique([0] + prefix)

    iterations: List[Dict] = []
    last_candidate_schedule: Optional[List[int]] = None

    for outer_it in range(max_outer_iters):
        cut_idx = prefix[-1]
        tail_budget = num_anchors - len(prefix) + 1

        if tail_budget <= 1 or cut_idx >= T - 1:
            iterations.append(
                {
                    "iter": outer_it,
                    "prefix": prefix.copy(),
                    "cut_idx": cut_idx,
                    "tail_budget": tail_budget,
                    "stop_reason": "prefix_budget_full_or_no_tail",
                }
            )
            break

        tail_features = tail_feature_fn(prefix)
        expected_tail_len = T - cut_idx
        if int(tail_features.shape[0]) != expected_tail_len:
            raise ValueError(
                "tail_feature_fn(prefix) should return {} tail features, "
                "but got {}.".format(expected_tail_len, tail_features.shape[0])
            )

        tb = min(tail_budget, max(1, tail_features.shape[0]))
        tail_local = dps_schedule(tail_features, tb, distance_fn)
        tail_global = [cut_idx + tau for tau in tail_local if tau > 0]
        candidate_schedule = sorted_unique(prefix + tail_global)

        new_tail_anchors = [a for a in tail_global if a not in prefix]
        absorbed = new_tail_anchors[:anchors_per_iter]
        new_prefix = sorted_unique(prefix + absorbed)

        if len(new_prefix) > num_anchors:
            new_prefix = new_prefix[:num_anchors]

        iterations.append(
            {
                "iter": outer_it,
                "prefix": prefix.copy(),
                "cut_idx": cut_idx,
                "tail_budget": tail_budget,
                "tail_local": tail_local,
                "tail_global": tail_global,
                "candidate_schedule": candidate_schedule,
                "absorbed": absorbed,
                "new_prefix": new_prefix.copy(),
            }
        )

        last_candidate_schedule = candidate_schedule

        if new_prefix == prefix or len(absorbed) == 0:
            break

        prefix = new_prefix

    if len(prefix) >= num_anchors or prefix[-1] >= T - 1:
        final_schedule = prefix[:num_anchors]
    else:
        cut_idx = prefix[-1]
        tail_budget = num_anchors - len(prefix) + 1
        tail_features = tail_feature_fn(prefix)
        expected_tail_len = T - cut_idx
        if int(tail_features.shape[0]) != expected_tail_len:
            raise ValueError(
                "tail_feature_fn(prefix) should return {} tail features, "
                "but got {}.".format(expected_tail_len, tail_features.shape[0])
            )

        tb = min(tail_budget, max(1, tail_features.shape[0]))
        tail_local = dps_schedule(tail_features, tb, distance_fn)
        tail_global = [cut_idx + tau for tau in tail_local if tau > 0]
        final_schedule = trim_anchors_to_budget(sorted_unique(prefix + tail_global), num_anchors)

    return IterFixResult(
        schedule=final_schedule,
        base_schedule=base,
        final_prefix=prefix,
        iterations=iterations,
        logs={
            "T": T,
            "num_anchors": num_anchors,
            "init_prefix_len": init_prefix_len,
            "anchors_per_iter": anchors_per_iter,
            "max_outer_iters": max_outer_iters,
            "last_candidate_schedule": last_candidate_schedule,
        },
    )


def proxy_tail_from_full_tensor(full_features: Tensor) -> TailFeatureFn:
    """
    tail_feature_fn(prefix) -> full_features[cut:] where cut = max(prefix).
    Matches legacy CacheQuant assumption (same trajectory suffix).
    """

    def tail_feature_fn(prefix: Sequence[int]) -> Tensor:
        cut = sorted_unique(prefix)[-1]
        return full_features[int(cut) :].clone()

    return tail_feature_fn

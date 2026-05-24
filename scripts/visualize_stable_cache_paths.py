#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stable Diffusion：对比「缓存决策」在 DDIM 去噪链上的分布（与模型内部 current_t ∈ slow_steps 一致）。

示例（interval N=2，100 步 DDIM）::

    cd CacheQuant-main
    python scripts/visualize_stable_cache_paths.py \\
        --ddim_steps 100 \\
        --replicate_interval 2 \\
        --out_png ./stable_cache_path_N2.png

依赖：CUDA、权重与配置路径存在；会加载 SD v1.4 一次并调用 ``dps_interval_online.resolve_interval_seq``。
no-cache 基线视为每一步都做 full UNet（slow_steps = 0..T-1）。

默认「DPS」使用 ``--dps_strategy``（默认 ``x0_standard``：pred_x0 轨迹 Fisher；
可选 ``hook_standard``：attention 特征轨迹）。
fixDPS / iterFixDPS 对应 ``x0_fix_dps`` / ``x0_iter_fix_dps``（与当前评估管线一致）。

轨迹曲线（默认开启）：相同初始噪声与文本下各跑一次完整 DDIM，对 **每一步**
``DiffusionWrapper``（``model.model``）的 **最终输出** \(o_t\)（CFG 下单次前向里 uncond/cond
拼接后的整体输出）记录：图 (a) \(\|o_t^{\mathrm{method}}-o_t^{\mathrm{nocache}}\|_2\)（相对
no-cache 的逐步 \(\epsilon\) 偏差）；图 (b) \(\|o_t-o_{t-1}\|_2\)。与 DDIM 步索引严格对齐
（不再 hook ``output_blocks[-2]``，避免缓存 shortcut 下中间层缺步）。

设置 ``--hybrid_tail_full_from_step K`` 时，特征曲线改为三线对比：全程 full、完整前缀策略、
以及「\(t<K\) 沿用该策略的 slow_steps、\(t\ge K\) 每步 full」的混合调度。
前缀策略由 ``--hybrid_prefix_strategy`` 选择：``iter_fix_dps``（默认）或 ``dps``（与 ``--dps_strategy`` 一致）。

``--latent_l2_diff_at_step K``：同一 \(z_T\) 下跑两条完整 DDIM（No cache vs Hybrid），用回调在刚刚完成第 \(K\) 次更新时抓取 latent，
输出 \(\|x^{\mathrm{hyb}}-x^{\mathrm{nc}}\|_2\) 及汇总 PNG（默认 ``./figures/latent_diff_step_K.png``）。

Hybrid 三线模式下额外生成 **差距曲线**（默认 ``./figures/hybrid_tail_gap_K.png``）：\(|\,\|o_t\|^{\mathrm{hyb}}-\|o_t\|^{\mathrm{nc}}\,|\) 与步间 \(\Delta o\) 的差距，
右列为 \(t\ge K\) **局部放大**；可用 ``--skip_hybrid_gap_figure`` 关闭。

图表按论文惯例：英文轴标签、面板 (a)(b)、serif、默认 ``--dpi 300``；可加 ``--out_pdf`` / ``--out_curves_pdf`` 导出矢量 PDF。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "mainldm", REPO / "mainddpm"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.util import instantiate_from_config
from quant.utils import seed_everything

_dio_path = REPO / "scripts" / "dps_interval_online.py"
_spec = importlib.util.spec_from_file_location("dps_interval_online", str(_dio_path))
dio = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(dio)

DEFAULT_PROMPT_FILE = REPO / "mainldm/prompt/PartTestPrompt.txt"
CONFIG = REPO / "mainldm/configs/stable-diffusion/v1-inference.yaml"
CKPT = REPO / "mainldm/models/ldm/stable-diffusion-v1/sd-v1-4.ckpt"

# Nature / IEEE–style readable palette (color-blind friendly)
CURVE_COLORS = ("#1b1b1b", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e")


def hybrid_prefix_then_full_slow_steps(prefix_slow: list[int], T: int, full_from_step: int) -> list[int]:
    """
    For ``t < full_from_step``, keep the given prefix ``slow_steps`` (full U-Net only on those indices).
    For ``t >= full_from_step``, force **every** step to full U-Net (matches no-cache in that suffix).

    Prefix may come from IterFixDPS, DPS (``--dps_strategy``), etc.

    ``full_from_step``: first DDIM index where the suffix is all-full; ``0`` → entire chain full;
    ``T`` → pure prefix schedule on ``0..T-1``.
    """
    if full_from_step < 0 or full_from_step > T:
        raise ValueError("full_from_step must be in [0, T], got {}".format(full_from_step))
    early = [int(t) for t in prefix_slow if 0 <= int(t) < full_from_step]
    late = list(range(full_from_step, T))
    return sorted(set(early + late))


def apply_publication_matplotlib_style() -> None:
    """Journal-style defaults: serif math, legible sizes, thin axes."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "DejaVu Serif",
                "Bitstream Vera Serif",
                "Computer Modern Roman",
            ],
            "mathtext.fontset": "dejavuserif",
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "0.85",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.alpha": 0.35,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _panel_label(ax, letter: str) -> None:
    ax.text(
        0.02,
        0.98,
        "({})".format(letter),
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def _dps_display_name(dps_key: str) -> str:
    if dps_key == "x0_standard":
        return r"DPS ($x_0$)"
    if dps_key == "hook_standard":
        return r"DPS (hook)"
    return dps_key


def save_figure_publication(fig: plt.Figure, path_png: Path, dpi: int, path_pdf: Path | None) -> None:
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_png), dpi=dpi, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    if path_pdf is not None:
        path_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(path_pdf), bbox_inches="tight", pad_inches=0.03, facecolor="white")


def plot_schedule_figure(
    mat: np.ndarray,
    rows_display: list[str],
    T: int,
    n: int,
    frac_full: np.ndarray,
    dps_key: str,
) -> plt.Figure:
    """Two-panel: (a) binary schedule heatmap, (b) fraction full-U-Net bar chart."""
    fig_h = max(5.5, 0.32 * len(rows_display) + 2.2)
    fig_w = min(7.2, max(6.8, T / 55.0))
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": [3.2, 1.1], "hspace": 0.35},
    )

    ax0 = axes[0]
    im = ax0.imshow(
        mat,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        extent=[-0.5, T - 0.5, len(rows_display) - 0.5, -0.5],
    )
    ax0.set_yticks(range(len(rows_display)))
    ax0.set_yticklabels(rows_display)
    ax0.set_xlabel(r"DDIM timestep index $t$")
    ax0.set_ylabel("Scheduling policy")
    subtitle = (
        r"Stable Diffusion latent DDIM ($T={}$, interval budget $N={}$); "
        r"dark = full U-Net forward, white = activation reuse"
    ).format(T, n)
    ax0.set_title(subtitle, pad=8)
    _panel_label(ax0, "a")
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.02)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["cache", "", "full"])
    cbar.ax.set_ylabel("Computation mode", rotation=270, labelpad=14)

    ax1 = axes[1]
    xpos = np.arange(len(rows_display))
    ax1.bar(xpos, frac_full, color="#4c72b0", edgecolor="black", linewidth=0.6, zorder=2)
    ax1.set_xticks(xpos)
    short_xtick = [
        "No cache",
        _dps_display_name(dps_key),
        "FixDPS",
        "IterFixDPS",
    ]
    ax1.set_xticklabels(short_xtick, rotation=15, ha="right")
    ax1.set_ylabel("Proportion of steps\n(full U-Net forward)")
    ax1.set_ylim(0, 1.08)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, zorder=0)
    for i, v in enumerate(frac_full):
        ax1.text(i, min(v + 0.03, 1.02), "{:.1f}%".format(100 * v), ha="center", fontsize=8)
    _panel_label(ax1, "b")

    return fig


def plot_feature_trajectory_figure(
    t_ax: np.ndarray,
    all_eps_dev: list[np.ndarray],
    all_d: list[np.ndarray],
    curve_legend: list[str],
    num_steps: int,
    *,
    title_suffix: str | None = None,
    mark_vertical_at_t: int | None = None,
) -> plt.Figure:
    """Two-panel: (a) $\|o_t^{\mathrm{method}}-o_t^{\mathrm{nocache}}\|_2$; (b) $\|o_t-o_{t-1}\|_2$."""
    fig_w = min(7.2, max(6.8, num_steps / 55.0))
    fig, (ax_a, ax_b) = plt.subplots(
        2,
        1,
        figsize=(fig_w, 6.2),
        sharex=True,
        gridspec_kw={"hspace": 0.28},
    )
    for i in range(len(curve_legend)):
        col = CURVE_COLORS[i % len(CURVE_COLORS)]
        ax_a.plot(t_ax, all_eps_dev[i], color=col, lw=1.35, label=curve_legend[i])
        ax_b.plot(t_ax, all_d[i], color=col, lw=1.35, label=curve_legend[i])

    if mark_vertical_at_t is not None and 0 <= mark_vertical_at_t <= num_steps:
        for ax in (ax_a, ax_b):
            ax.axvline(
                float(mark_vertical_at_t) - 0.5,
                color="0.35",
                ls="--",
                lw=0.9,
                zorder=0,
                alpha=0.85,
            )

    ax_a.set_ylabel(
        r"$ \| o_t^{\mathrm{method}} - o_t^{\mathrm{nocache}} \|_2 $"
    )
    ax_a.legend(loc="best", ncol=2, columnspacing=0.9, handlelength=1.8, fontsize=8)
    ax_a.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    base_title = (
        r"Step-wise $\epsilon$ deviation vs.\ no-cache full U-Net "
        r"($\|o_t^{\mathrm{method}}-o_t^{\mathrm{nocache}}\|_2$; shared $z_T$, text)"
    )
    ax_a.set_title(base_title if not title_suffix else "{}\n{}".format(base_title, title_suffix))
    _panel_label(ax_a, "a")

    ax_b.set_ylabel(r"$ \| o_t - o_{t-1} \|_2 $")
    ax_b.set_xlabel(r"DDIM timestep index $t$")
    ax_b.legend(loc="best", ncol=2, columnspacing=0.9, handlelength=1.8, fontsize=8)
    ax_b.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    _panel_label(ax_b, "b")

    return fig


def load_stable(device: torch.device):
    print("Loading Stable Diffusion...")
    config = OmegaConf.load(str(CONFIG))
    pl_sd = torch.load(str(CKPT), map_location="cpu")
    sd = pl_sd["state_dict"] if isinstance(pl_sd, dict) and "state_dict" in pl_sd else pl_sd
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model = model.to(device)
    model.eval()
    return model


def mask_from_slow_steps(slow_steps: list[int], T: int) -> np.ndarray:
    """Binary mask length T: 1 = full UNet (slow), 0 = cache reuse."""
    m = np.zeros(T, dtype=np.float32)
    for s in slow_steps:
        si = int(s)
        if 0 <= si < T:
            m[si] = 1.0
    return m


def _clean_globalvar():
    try:
        import ldm.globalvar as globalvar

        globalvar.removeInput()
    except Exception:
        pass


class DenoiserOutputHook:
    """
    挂在 ``LatentDiffusion.model``（DiffusionWrapper）上：每次 DDIM 内调用 ``apply_model``
    都会触发一次前向，记录 **该步用于更新的完整 UNet 输出** 的全局 L2 范数及步间差分。

    与挂在 ``output_blocks[-2]`` 不同：缓存路径下中间块可能走 shortcut，但 Wrapper 仍每步
    返回与 ``slow_steps`` 一致的最终张量，故序列长度与 DDIM 步数对齐。

    ``ref_outputs``：与 no-cache 基线逐步对齐的 \(o_t\) 列表，用于记录
    \(\|o_t^{\mathrm{method}}-o_t^{\mathrm{nocache}}\|_2\)。
    ``keep_outputs``：为 True 时保存每步 \(o_t\)（供后续方法作参考）。
    """

    def __init__(
        self,
        diffusion_wrapper: torch.nn.Module,
        *,
        ref_outputs: list[torch.Tensor] | None = None,
        keep_outputs: bool = False,
    ):
        self.norms: list[float] = []
        self.deltas: list[float] = []
        self.eps_dev: list[float] = []
        self.outputs: list[torch.Tensor] = []
        self._prev: torch.Tensor | None = None
        self._ref_outputs = ref_outputs
        self._keep_outputs = keep_outputs
        self._step = 0
        self._hook = diffusion_wrapper.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        t = (
            out
            if isinstance(out, torch.Tensor)
            else (out[0] if isinstance(out, (list, tuple)) and len(out) > 0 else out)
        )
        if not isinstance(t, torch.Tensor):
            return
        x = t.detach().float()
        nf = float(torch.norm(x.reshape(-1), p=2).cpu())
        self.norms.append(nf)
        if self._prev is not None:
            df = float(torch.norm((x - self._prev).reshape(-1), p=2).cpu())
        else:
            df = 0.0
        self.deltas.append(df)
        if self._ref_outputs is not None and self._step < len(self._ref_outputs):
            ref = self._ref_outputs[self._step]
            if ref.device != x.device:
                ref = ref.to(x.device)
            dev = float(torch.norm((x - ref).reshape(-1), p=2).cpu())
            self.eps_dev.append(dev)
        if self._keep_outputs:
            self.outputs.append(x.clone().cpu())
        self._prev = x.clone()
        self._step += 1

    def remove(self):
        self._hook.remove()


def sample_stable_feature_trajectory(
    model,
    *,
    ddim_steps: int,
    eta: float,
    scale: float,
    no_cache: bool,
    slow_steps: list[int],
    x_T: torch.Tensor,
    c,
    uc,
    ref_outputs: list[torch.Tensor] | None = None,
    keep_outputs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[torch.Tensor] | None]:
    _reset_wrapper_cache_state(model)
    hook = DenoiserOutputHook(
        model.model, ref_outputs=ref_outputs, keep_outputs=keep_outputs
    )
    model.model.reset_current_t()
    try:
        model.model.reset_no_cache(no_cache)
        sampler = DDIMSampler(model, slow_steps=list(slow_steps))
        shape = list(x_T.shape[1:])
        bs = x_T.shape[0]
        with torch.no_grad():
            sampler.sample(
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
    finally:
        hook.remove()
        _clean_globalvar()
    nrm = np.asarray(hook.norms, dtype=np.float64)
    dlt = np.asarray(hook.deltas, dtype=np.float64)
    eps = (
        np.asarray(hook.eps_dev, dtype=np.float64)
        if ref_outputs is not None
        else None
    )
    outs = hook.outputs if keep_outputs else None
    return nrm, dlt, eps, outs


def _align_length(a: np.ndarray, T: int, name: str) -> np.ndarray:
    if a.size == T:
        return a
    print(
        "Warning: {} length {} != T={}; trim/pad for plotting.".format(name, a.size, T),
        file=sys.stderr,
    )
    if a.size > T:
        return a[:T].copy()
    out = np.zeros(T, dtype=np.float64)
    out[: a.size] = a
    return out


def _reset_wrapper_cache_state(model) -> None:
    """Clear CacheQuant per-run state so two DDIM runs with same ``x_T`` are independent."""
    w = getattr(model, "model", None)
    if w is None:
        return
    if hasattr(w, "reset_current_t"):
        w.reset_current_t()
    if hasattr(w, "prv_feature"):
        w.prv_feature = None


def ddim_capture_latent_after_updates(
    model,
    *,
    ddim_steps: int,
    eta: float,
    scale: float,
    no_cache: bool,
    slow_steps: list[int],
    x_T: torch.Tensor,
    c,
    uc,
    capture_after_updates: int,
) -> torch.Tensor:
    """
    Return latent ``img`` **after** ``capture_after_updates`` DDIM iterations (1-based count),
    i.e. callback fires when loop index ``i == capture_after_updates - 1``.
    """
    if not (1 <= capture_after_updates <= ddim_steps):
        raise ValueError(
            "capture_after_updates must be in [1, ddim_steps], got {}".format(capture_after_updates)
        )
    slot: dict[str, torch.Tensor] = {}

    def img_cb(img_tensor: torch.Tensor, i: int) -> None:
        if i == capture_after_updates - 1:
            slot["x"] = img_tensor.detach().clone()

    _reset_wrapper_cache_state(model)
    model.model.reset_no_cache(no_cache)
    sampler = DDIMSampler(model, slow_steps=list(slow_steps))
    shape = list(x_T.shape[1:])
    bs = x_T.shape[0]
    try:
        with torch.no_grad():
            sampler.sample(
                ddim_steps,
                conditioning=c,
                batch_size=bs,
                shape=shape,
                eta=eta,
                verbose=False,
                x_T=x_T,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=uc,
                img_callback=img_cb,
            )
    finally:
        _clean_globalvar()
        _reset_wrapper_cache_state(model)

    if "x" not in slot:
        raise RuntimeError(
            "DDIM img_callback did not capture latent (expected at step {}).".format(capture_after_updates)
        )
    return slot["x"]


def ddim_collect_latent_trajectory(
    model,
    *,
    ddim_steps: int,
    eta: float,
    scale: float,
    no_cache: bool,
    slow_steps: list[int],
    x_T: torch.Tensor,
    c,
    uc,
) -> list[torch.Tensor]:
    """
    After each DDIM iteration, record current latent ``img`` (length = ``ddim_steps``),
    aligned with the same step index as ``img_callback`` / denoiser hooks.
    """
    trajectory: list[torch.Tensor] = []

    def img_cb(img_tensor: torch.Tensor, i: int) -> None:
        trajectory.append(img_tensor.detach().clone())

    _reset_wrapper_cache_state(model)
    model.model.reset_no_cache(no_cache)
    sampler = DDIMSampler(model, slow_steps=list(slow_steps))
    shape = list(x_T.shape[1:])
    bs = x_T.shape[0]
    try:
        with torch.no_grad():
            sampler.sample(
                ddim_steps,
                conditioning=c,
                batch_size=bs,
                shape=shape,
                eta=eta,
                verbose=False,
                x_T=x_T,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=uc,
                img_callback=img_cb,
            )
    finally:
        _clean_globalvar()
        _reset_wrapper_cache_state(model)

    if len(trajectory) != ddim_steps:
        raise RuntimeError(
            "Expected {} latent snapshots, got {}".format(ddim_steps, len(trajectory))
        )
    return trajectory


def plot_latent_pixel_gap_figure(
    t_ax: np.ndarray,
    latent_l2_gap: np.ndarray,
    pixel_l2_gap: np.ndarray,
    K: int,
    num_steps: int,
) -> plt.Figure:
    """
    Per-step Hybrid vs No-cache: latent-space L2 distance and VAE-decoded image L2 distance.
    Mathtext uses only constructs supported by older matplotlib.
    """
    fig_w = min(14.0, max(11.0, num_steps / 42.0))
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, 6.9), constrained_layout=True)
    ax00, ax01 = axes[0]
    ax10, ax11 = axes[1]
    c_lat = "#7b3294"
    c_pix = "#008837"

    for ax in (ax00, ax01):
        ax.plot(t_ax, latent_l2_gap, color=c_lat, lw=1.35)
        ax.axvline(float(K) - 0.5, color="0.35", ls="--", lw=0.9, alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax00.set_xlim(-0.5, num_steps - 0.5)
    ax00.set_xlabel(r"DDIM step index $t$")
    ax00.set_ylabel(r"$\Vert x_t^{\mathrm{hyb}} - x_t^{\mathrm{nc}} \Vert_2$ (latent)")
    ax00.set_title("Latent trajectory mismatch (same $z_T$)")
    _panel_label(ax00, "a")

    if K < num_steps:
        sl = slice(K, num_steps)
        ax01.plot(t_ax[sl], latent_l2_gap[sl], color=c_lat, lw=1.5)
        ax01.set_xlim(float(K) - 0.5, float(num_steps) - 0.5)
        ax01.set_xlabel(r"DDIM step index $t$")
        ax01.set_ylabel(ax00.get_ylabel())
        ax01.set_title(r"Zoom: $t \geq {}$".format(K))
    else:
        ax01.text(
            0.5,
            0.5,
            r"$K \geq T$: no tail",
            ha="center",
            va="center",
            transform=ax01.transAxes,
            fontsize=10,
        )
    _panel_label(ax01, "b")

    for ax in (ax10, ax11):
        ax.plot(t_ax, pixel_l2_gap, color=c_pix, lw=1.35)
        ax.axvline(float(K) - 0.5, color="0.35", ls="--", lw=0.9, alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax10.set_xlim(-0.5, num_steps - 0.5)
    ax10.set_xlabel(r"DDIM step index $t$")
    ax10.set_ylabel(r"$\Vert I_t^{\mathrm{hyb}} - I_t^{\mathrm{nc}} \Vert_2$ (decoded)")
    ax10.set_title("Decoded image mismatch ($I_t = \mathrm{decode}(x_t)$)")
    _panel_label(ax10, "c")

    if K < num_steps:
        sl = slice(K, num_steps)
        ax11.plot(t_ax[sl], pixel_l2_gap[sl], color=c_pix, lw=1.5)
        ax11.set_xlim(float(K) - 0.5, float(num_steps) - 0.5)
        ax11.set_xlabel(r"DDIM step index $t$")
        ax11.set_ylabel(ax10.get_ylabel())
        ax11.set_title(r"Zoom: $t \geq {}$".format(K))
    else:
        ax11.text(
            0.5,
            0.5,
            r"$K \geq T$: no tail",
            ha="center",
            va="center",
            transform=ax11.transAxes,
            fontsize=10,
        )
    _panel_label(ax11, "d")

    return fig


def plot_latent_hybrid_vs_nocache_figure(
    l2: float,
    k_updates: int,
    hybrid_prefix_plain: str,
) -> plt.Figure:
    """
    Scalar summary for latent L2 gap. Uses ``Figure.text`` (not ``axis('off')``) so
    ``bbox_inches='tight'`` does not crop to an empty box; caption uses plain ASCII.
    """
    fig = plt.figure(figsize=(6.8, 3.9))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.14)

    fig.text(
        0.5,
        0.82,
        "Latent mismatch after {} DDIM updates (same z_T, text conditioning)".format(k_updates),
        ha="center",
        va="center",
        fontsize=11,
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.52,
        r"$\|x_{\mathrm{hyb}} - x_{\mathrm{nc}}\|_2 = %.6g$" % (l2,),
        ha="center",
        va="center",
        fontsize=14,
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.22,
        (
            "Hybrid ({prefix}): prefix schedule for t < {k}; full U-Net each step for t ≥ {k}. "
            "No cache: full U-Net every step."
        ).format(prefix=hybrid_prefix_plain, k=k_updates),
        ha="center",
        va="center",
        fontsize=10,
        transform=fig.transFigure,
    )
    return fig


def plot_hybrid_tail_gap_figure(
    t_ax: np.ndarray,
    gap_norm: np.ndarray,
    gap_delta: np.ndarray,
    K: int,
    num_steps: int,
) -> plt.Figure:
    """
    2×2 panels: (a)(c) full chain; (b)(d) zoom on ``t >= K`` where Hybrid suffix matches no-cache
    (both full U-Net), highlighting residual mismatch from the prefix.
    """
    fig_w = min(14.0, max(11.0, num_steps / 42.0))
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, 6.9), constrained_layout=True)
    ax00, ax01 = axes[0]
    ax10, ax11 = axes[1]
    c_norm = "#b2182b"
    c_delta = "#2166ac"

    for ax in (ax00, ax01):
        ax.plot(t_ax, gap_norm, color=c_norm, lw=1.35)
        ax.axvline(float(K) - 0.5, color="0.35", ls="--", lw=0.9, alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax00.set_xlim(-0.5, num_steps - 0.5)
    ax00.set_xlabel(r"DDIM step index $t$")
    # Avoid \bigl/\bigr (unsupported in matplotlib mathtext); use \Vert for L2 norm.
    ax00.set_ylabel(
        r"$\left| \Vert o_t \Vert_{2}^{\mathrm{hyb}} - \Vert o_t \Vert_{2}^{\mathrm{nc}} \right|$"
    )
    ax00.set_title(r"Gap in denoiser-output norm (Hybrid $-$ No cache)")
    _panel_label(ax00, "a")

    if K < num_steps:
        sl = slice(K, num_steps)
        ax01.plot(t_ax[sl], gap_norm[sl], color=c_norm, lw=1.5)
        ax01.set_xlim(float(K) - 0.5, float(num_steps) - 0.5)
        ax01.set_xlabel(r"DDIM step index $t$")
        ax01.set_ylabel(ax00.get_ylabel())
        ax01.set_title(r"Zoom: $t \geq {}$ (both trajectories use full U-Net each step)".format(K))
    else:
        ax01.text(
            0.5,
            0.5,
            r"$K \geq T$: no strict tail to zoom",
            ha="center",
            va="center",
            transform=ax01.transAxes,
            fontsize=10,
        )
    _panel_label(ax01, "b")

    for ax in (ax10, ax11):
        ax.plot(t_ax, gap_delta, color=c_delta, lw=1.35)
        ax.axvline(float(K) - 0.5, color="0.35", ls="--", lw=0.9, alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax10.set_xlim(-0.5, num_steps - 0.5)
    ax10.set_xlabel(r"DDIM step index $t$")
    ax10.set_ylabel(
        r"$\left| \Vert \Delta o_t \Vert_{2}^{\mathrm{hyb}}"
        r" - \Vert \Delta o_t \Vert_{2}^{\mathrm{nc}} \right|$"
    )
    ax10.set_title(r"Gap in successive-output difference norm")
    _panel_label(ax10, "c")

    if K < num_steps:
        sl = slice(K, num_steps)
        ax11.plot(t_ax[sl], gap_delta[sl], color=c_delta, lw=1.5)
        ax11.set_xlim(float(K) - 0.5, float(num_steps) - 0.5)
        ax11.set_xlabel(r"DDIM step index $t$")
        ax11.set_ylabel(ax10.get_ylabel())
        ax11.set_title(r"Zoom: $t \geq {}$".format(K))
    else:
        ax11.text(
            0.5,
            0.5,
            r"$K \geq T$: no strict tail to zoom",
            ha="center",
            va="center",
            transform=ax11.transAxes,
            fontsize=10,
        )
    _panel_label(ax11, "d")

    return fig


def resolve_seq(args_ns, model, strategy: str) -> list[int]:
    calib_dir = Path(args_ns.calibration_dir).resolve()
    auto_dir = Path(args_ns.auto_calibration_dir).resolve()
    seed = args_ns.calibration_seed if args_ns.calibration_seed is not None else args_ns.base_seed
    return dio.resolve_interval_seq(
        model,
        model_key="stable",
        kind="stable",
        strategy=strategy,
        ddim_steps=args_ns.ddim_steps,
        n=args_ns.replicate_interval,
        calib_dir=calib_dir,
        auto_calib_dir=auto_dir,
        stable_benchmark=args_ns.stable_benchmark,
        save_online=not args_ns.no_save_online_calibration,
        ddim_eta=args_ns.ddim_eta,
        imagenet_scale=1.5,
        stable_scale=args_ns.stable_scale,
        stable_C=args_ns.stable_C,
        stable_H=args_ns.stable_H,
        stable_W=args_ns.stable_W,
        stable_f=args_ns.stable_f,
        stable_prompt=args_ns.stable_prompt,
        stable_prompt_file=args_ns.stable_prompt_file,
        calib_batch=args_ns.calib_batch,
        prefix_anchor_count=args_ns.prefix_anchor_count,
        iter_max_rounds=args_ns.iter_max_rounds,
        iter_anchors_per_round=args_ns.iter_anchors_per_round,
        fixdps_use_fisher_base=args_ns.fixdps_use_fisher_base,
        calibration_seed=seed,
        calib_feature_type=args_ns.calib_feature_type,
        num_classes=1000,
        stable_calib_num_samples=args_ns.stable_calib_num_samples,
    )


def main():
    ap = argparse.ArgumentParser(description="Visualize slow_steps along DDIM chain (Stable).")
    ap.add_argument("--ddim_steps", type=int, default=100)
    ap.add_argument("--replicate_interval", type=int, default=2, help="即评估里的 N / cache interval")
    ap.add_argument("--out_png", type=str, default="./stable_cache_path_vis.png")
    ap.add_argument("--out_json", type=str, default=None, help="可选：导出各策略 slow_steps 列表")
    ap.add_argument("--calibration_dir", type=str, default="./calibration")
    ap.add_argument("--auto_calibration_dir", type=str, default="./calibration/auto")
    ap.add_argument("--no_save_online_calibration", action="store_true")
    ap.add_argument("--calib_batch", type=int, default=8)
    ap.add_argument("--prefix_anchor_count", type=int, default=3)
    ap.add_argument("--calib_feature_type", type=str, default="x0", choices=["x0", "xt"])
    ap.add_argument("--base_seed", type=int, default=1234)
    ap.add_argument("--calibration_seed", type=int, default=None)
    ap.add_argument("--stable_benchmark", type=str, default="parti")
    ap.add_argument("--stable_scale", type=float, default=7.5)
    ap.add_argument("--stable_H", type=int, default=512)
    ap.add_argument("--stable_W", type=int, default=512)
    ap.add_argument("--stable_C", type=int, default=4)
    ap.add_argument("--stable_f", type=int, default=8)
    ap.add_argument("--stable_prompt", type=str, default="a professional photograph of a landscape")
    ap.add_argument("--stable_prompt_file", type=str, default=str(DEFAULT_PROMPT_FILE))
    ap.add_argument("--stable_calib_num_samples", type=int, default=256)
    ap.add_argument("--iter_max_rounds", type=int, default=10)
    ap.add_argument("--iter_anchors_per_round", type=int, default=None)
    ap.add_argument("--fixdps_use_fisher_base", action="store_true")
    ap.add_argument("--ddim_eta", type=float, default=0.0)
    ap.add_argument(
        "--dps_strategy",
        type=str,
        default="x0_standard",
        choices=["x0_standard", "hook_standard"],
        help="图中「DPS」一行对应的策略名",
    )
    ap.add_argument(
        "--out_curves_png",
        type=str,
        default="./stable_feature_curves.png",
        help="Denoiser output eps-dev vs no-cache / step delta curves (PNG)",
    )
    ap.add_argument(
        "--skip_feature_curves",
        action="store_true",
        help="不做四次完整采样，仅输出缓存决策热图",
    )
    ap.add_argument(
        "--trajectory_seed",
        type=int,
        default=42,
        help="Trajectory curves: shared x_T, conditioning, RNG across four policies",
    )
    ap.add_argument("--dpi", type=int, default=300, help="Raster figure resolution (PNG)")
    ap.add_argument(
        "--out_pdf",
        type=str,
        default=None,
        help="Optional vector PDF for cache-schedule figure (same layout as --out_png)",
    )
    ap.add_argument(
        "--out_curves_pdf",
        type=str,
        default=None,
        help="Optional vector PDF for feature-trajectory figure",
    )
    ap.add_argument(
        "--hybrid_tail_full_from_step",
        type=int,
        default=None,
        metavar="K",
        help=(
            "If set: feature curves switch to a 3-way comparison — No cache vs full prefix policy vs "
            "hybrid (prefix slow_steps for t<K, all full U-Net for t≥K). See --hybrid_prefix_strategy."
        ),
    )
    ap.add_argument(
        "--hybrid_prefix_strategy",
        type=str,
        default="iter_fix_dps",
        choices=["iter_fix_dps", "dps"],
        help=(
            "With --hybrid_tail_full_from_step: which schedule defines the prefix (t<K). "
            "'iter_fix_dps': x0_iter_fix_dps slow_steps (prefix anchors via --prefix_anchor_count). "
            "'dps': same slow_steps as --dps_strategy (x0_standard / hook_standard)."
        ),
    )
    ap.add_argument(
        "--latent_l2_diff_at_step",
        type=int,
        default=None,
        metavar="K",
        help=(
            "After K DDIM updates (same z_T as trajectory curves), compute "
            "||x_hyb - x_nc||_2 in latent space. Hybrid uses --hybrid_prefix_strategy with "
            "switch at K. Writes --out_latent_l2_png."
        ),
    )
    ap.add_argument(
        "--out_latent_l2_png",
        type=str,
        default=None,
        help="PNG path for latent L2 summary (default: ./figures/latent_diff_step_K.png)",
    )
    ap.add_argument(
        "--export_per_step_latent_image_gap",
        action="store_true",
        help=(
            "Requires --hybrid_tail_full_from_step: after each DDIM step, compute "
            "||x_hyb-x_nc||_2 in latent space and ||decode(x_hyb)-decode(x_nc)||_2 in pixel space "
            "(2*T VAE decodes; slow). Writes --out_latent_image_gap_png."
        ),
    )
    ap.add_argument(
        "--out_latent_image_gap_png",
        type=str,
        default=None,
        help="PNG for per-step latent + decoded-pixel gap figure (default ./figures/hybrid_latent_pixel_gap_K.png)",
    )
    ap.add_argument(
        "--out_latent_image_gap_pdf",
        type=str,
        default=None,
        help="Optional PDF for per-step latent/image gap figure",
    )
    ap.add_argument(
        "--out_hybrid_gap_png",
        type=str,
        default=None,
        help="With hybrid 3-way curves: save Hybrid vs No-cache gap figure (default ./figures/hybrid_tail_gap_K.png)",
    )
    ap.add_argument(
        "--out_hybrid_gap_pdf",
        type=str,
        default=None,
        help="Optional PDF for hybrid gap figure",
    )
    ap.add_argument(
        "--skip_hybrid_gap_figure",
        action="store_true",
        help="Do not write hybrid tail gap / zoom figure even when --hybrid_tail_full_from_step is set",
    )
    args = ap.parse_args()

    apply_publication_matplotlib_style()
    plt.rcParams["savefig.dpi"] = args.dpi

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Warning: CUDA 不可用；标定前向可能极慢或 OOM。", file=sys.stderr)

    T = args.ddim_steps
    n = args.replicate_interval

    model = load_stable(device)

    dps = args.dps_strategy
    rows_display = [
        "No cache (full U-Net)",
        (
            r"DPS ($x_0$), Fisher"
            if dps == "x0_standard"
            else r"DPS (hook), Fisher"
        ),
        "FixDPS",
        "IterFixDPS",
    ]
    rows_report = [
        "no_cache_full_unet",
        "DPS_{}".format(dps),
        "x0_fix_dps",
        "x0_iter_fix_dps",
    ]
    strategies = [None, dps, "x0_fix_dps", "x0_iter_fix_dps"]

    masks = []
    seqs: dict[str, list[int]] = {}

    # no-cache: 全程 slow
    nc = list(range(T))
    masks.append(mask_from_slow_steps(nc, T))
    seqs["no_cache"] = nc

    for strat in strategies[1:]:
        print("Resolving:", strat, "...")
        seq = resolve_seq(args, model, strat)
        seqs[strat] = [int(x) for x in seq]
        masks.append(mask_from_slow_steps(seqs[strat], T))

    mat = np.stack(masks, axis=0)
    frac_full = mat.mean(axis=1)

    curve_legend_pub = [
        "No cache",
        _dps_display_name(dps),
        "FixDPS",
        "IterFixDPS",
    ]

    feature_report: dict = {}
    trajectory_do = (
        (not args.skip_feature_curves)
        or (args.latent_l2_diff_at_step is not None)
        or args.export_per_step_latent_image_gap
    )

    if trajectory_do:
        seed_everything(args.trajectory_seed)
        random.seed(args.trajectory_seed)
        torch.manual_seed(args.trajectory_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.trajectory_seed)

        H, W, f = args.stable_H, args.stable_W, args.stable_f
        shape_lat = (args.stable_C, H // f, W // f)
        pf = Path(args.stable_prompt_file).expanduser()
        if pf.is_file():
            lines = [
                ln.strip()
                for ln in pf.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip()
            ]
            prompt = lines[0] if lines else args.stable_prompt
        else:
            prompt = args.stable_prompt

        uc = model.get_learned_conditioning([""])
        c = model.get_learned_conditioning([prompt])
        x_T = torch.randn(1, *shape_lat, device=device)

        if args.latent_l2_diff_at_step is not None:
            Klat = int(args.latent_l2_diff_at_step)
            if not (1 <= Klat <= T):
                raise SystemExit(
                    "latent_l2_diff_at_step must be in [1, ddim_steps], got {}".format(Klat)
                )
            hpre = args.hybrid_prefix_strategy
            if hpre == "iter_fix_dps":
                prefix_seq_lat = seqs["x0_iter_fix_dps"]
                hybrid_pl_plain = "IterFixDPS"
            else:
                prefix_seq_lat = seqs[dps]
                hybrid_pl_plain = "DPS ({})".format(dps)
            sp_hybrid_lat = hybrid_prefix_then_full_slow_steps(prefix_seq_lat, T, Klat)
            print(
                "Latent L2: capture after {} DDIM updates (hybrid prefix={}, switch at {})".format(
                    Klat, hpre, Klat
                )
            )
            x_nc_lat = ddim_capture_latent_after_updates(
                model,
                ddim_steps=T,
                eta=args.ddim_eta,
                scale=args.stable_scale,
                no_cache=True,
                slow_steps=list(range(T)),
                x_T=x_T,
                c=c,
                uc=uc,
                capture_after_updates=Klat,
            )
            x_hyb_lat = ddim_capture_latent_after_updates(
                model,
                ddim_steps=T,
                eta=args.ddim_eta,
                scale=args.stable_scale,
                no_cache=False,
                slow_steps=sp_hybrid_lat,
                x_T=x_T,
                c=c,
                uc=uc,
                capture_after_updates=Klat,
            )
            l2_lat = float(
                torch.norm((x_hyb_lat - x_nc_lat).reshape(-1), p=2).cpu().item()
            )
            feature_report["latent_hybrid_vs_nocache"] = {
                "l2_latent": l2_lat,
                "K_after_ddim_updates": Klat,
                "hybrid_slow_steps": [int(x) for x in sp_hybrid_lat],
                "hybrid_prefix_strategy": hpre,
            }
            fig_l2 = plot_latent_hybrid_vs_nocache_figure(l2_lat, Klat, hybrid_pl_plain)
            out_l2_arg = args.out_latent_l2_png
            if not out_l2_arg:
                out_l2_arg = str(REPO / "figures" / "latent_diff_step_{}.png".format(Klat))
            out_l2_path = Path(out_l2_arg).expanduser().resolve()
            out_l2_path.parent.mkdir(parents=True, exist_ok=True)
            fig_l2.savefig(
                str(out_l2_path),
                dpi=args.dpi,
                bbox_inches="tight",
                pad_inches=0.35,
                facecolor="white",
            )
            plt.close(fig_l2)
            print("Wrote {}  (||x_hyb - x_nc||_2 = {:.6g})".format(out_l2_path, l2_lat))

        if not args.skip_feature_curves:
            _reset_wrapper_cache_state(model)

            hybrid_K = args.hybrid_tail_full_from_step
            if hybrid_K is not None:
                hpre = args.hybrid_prefix_strategy
                if hpre == "iter_fix_dps":
                    prefix_seq = seqs["x0_iter_fix_dps"]
                    mid_key = "x0_iter_fix_dps"
                    hybrid_curve_key = "hybrid_iterfix_tail_full"
                    mid_label = "IterFixDPS"
                    hy_label = r"Hybrid: IterFix if $t<{}$, else full".format(hybrid_K)
                else:
                    prefix_seq = seqs[dps]
                    mid_key = dps
                    hybrid_curve_key = "hybrid_dps_tail_full"
                    mid_label = _dps_display_name(dps)
                    hy_label = r"Hybrid: DPS if $t<{}$, else full".format(hybrid_K)
                sp_hybrid = hybrid_prefix_then_full_slow_steps(prefix_seq, T, hybrid_K)
                print(
                    "Hybrid slow_steps (prefix={}): prefix schedule on t<{}, full U-Net on t≥{} "
                    "({} slow indices vs {} no-cache)".format(
                        hpre, hybrid_K, hybrid_K, len(sp_hybrid), T
                    )
                )
                keys_curve = ["no_cache", mid_key, hybrid_curve_key]
                curve_legend_hybrid = [
                    "No cache (all full)",
                    mid_label,
                    hy_label,
                ]
            else:
                keys_curve = ["no_cache", dps, "x0_fix_dps", "x0_iter_fix_dps"]
                curve_legend_hybrid = curve_legend_pub

            all_n: list[np.ndarray] = []
            all_eps: list[np.ndarray] = []
            all_d: list[np.ndarray] = []
            ref_outputs: list[torch.Tensor] | None = None
            for key in keys_curve:
                if key == "no_cache":
                    nc_flag = True
                    sp = list(range(T))
                elif key in ("hybrid_iterfix_tail_full", "hybrid_dps_tail_full"):
                    nc_flag = False
                    sp = sp_hybrid
                else:
                    nc_flag = False
                    sp = seqs[key]
                print("Feature trajectory:", key, "...")
                is_nc = key == "no_cache"
                nrm, dlt, eps, outs = sample_stable_feature_trajectory(
                    model,
                    ddim_steps=T,
                    eta=args.ddim_eta,
                    scale=args.stable_scale,
                    no_cache=nc_flag,
                    slow_steps=sp,
                    x_T=x_T,
                    c=c,
                    uc=uc,
                    ref_outputs=None if is_nc else ref_outputs,
                    keep_outputs=is_nc,
                )
                if is_nc:
                    if outs is None or len(outs) == 0:
                        raise RuntimeError(
                            "no-cache trajectory did not record denoiser outputs"
                        )
                    ref_outputs = outs
                    eps = np.zeros(len(outs), dtype=np.float64)
                elif eps is None:
                    raise RuntimeError(
                        "trajectory {} missing eps_dev vs no-cache (ref length {})".format(
                            key, len(ref_outputs) if ref_outputs else 0
                        )
                    )
                nrm = _align_length(nrm, T, "{} ||o||".format(key))
                dlt = _align_length(dlt, T, "{} Δo".format(key))
                eps = _align_length(eps, T, "{} ||o-o_nc||".format(key))
                all_n.append(nrm)
                all_eps.append(eps)
                all_d.append(dlt)
                feature_report[key] = {
                    "l2_norm": nrm.tolist(),
                    "delta_l2": dlt.tolist(),
                    "eps_dev_vs_nocache": eps.tolist(),
                }
                if key in ("hybrid_iterfix_tail_full", "hybrid_dps_tail_full"):
                    feature_report[key]["slow_steps"] = sp_hybrid
                    feature_report[key]["full_from_step"] = hybrid_K
                    feature_report[key]["prefix_strategy"] = args.hybrid_prefix_strategy

            t_ax = np.arange(T)
            feat_title_suffix = None
            feat_vline = None
            if hybrid_K is not None:
                if args.hybrid_prefix_strategy == "iter_fix_dps":
                    feat_title_suffix = (
                        "Hybrid: IterFixDPS on $t<{}$; full U-Net each step for "
                        r"$t \geq {}$ (--prefix_anchor_count={}).".format(
                            hybrid_K, hybrid_K, args.prefix_anchor_count
                        )
                    )
                else:
                    feat_title_suffix = (
                        "Hybrid: DPS ({}) on $t<{}$; full U-Net each step for "
                        r"$t \geq {}$.".format(dps, hybrid_K, hybrid_K)
                    )
                feat_vline = hybrid_K if 0 < hybrid_K <= T else None
            fig_c = plot_feature_trajectory_figure(
                t_ax,
                all_eps,
                all_d,
                curve_legend_hybrid,
                T,
                title_suffix=feat_title_suffix,
                mark_vertical_at_t=feat_vline,
            )
            out_c = Path(args.out_curves_png).expanduser().resolve()
            curves_pdf = Path(args.out_curves_pdf).expanduser().resolve() if args.out_curves_pdf else None
            save_figure_publication(fig_c, out_c, args.dpi, curves_pdf)
            plt.close(fig_c)
            print("Wrote", out_c)
            if curves_pdf:
                print("Wrote", curves_pdf)

            if hybrid_K is not None and not args.skip_hybrid_gap_figure and len(all_n) >= 3:
                gap_norm = np.abs(all_n[2] - all_n[0])
                gap_delta = np.abs(all_d[2] - all_d[0])
                feature_report["hybrid_vs_nocache_gap"] = {
                    "gap_norm_o": gap_norm.tolist(),
                    "gap_delta_o": gap_delta.tolist(),
                    "zoom_from_step": int(hybrid_K),
                }
                fig_gap = plot_hybrid_tail_gap_figure(t_ax, gap_norm, gap_delta, hybrid_K, T)
                ogp = args.out_hybrid_gap_png
                if not ogp:
                    ogp = str(REPO / "figures" / "hybrid_tail_gap_K{}.png".format(hybrid_K))
                ogp_path = Path(ogp).expanduser().resolve()
                gap_pdf = Path(args.out_hybrid_gap_pdf).expanduser().resolve() if args.out_hybrid_gap_pdf else None
                save_figure_publication(fig_gap, ogp_path, args.dpi, gap_pdf)
                plt.close(fig_gap)
                print("Wrote", ogp_path)
                if gap_pdf:
                    print("Wrote", gap_pdf)

        if args.export_per_step_latent_image_gap:
            if args.hybrid_tail_full_from_step is None:
                raise SystemExit(
                    "--export_per_step_latent_image_gap requires --hybrid_tail_full_from_step"
                )
            hk_pi = int(args.hybrid_tail_full_from_step)
            hpre_pi = args.hybrid_prefix_strategy
            if hpre_pi == "iter_fix_dps":
                sp_pi = hybrid_prefix_then_full_slow_steps(seqs["x0_iter_fix_dps"], T, hk_pi)
            else:
                sp_pi = hybrid_prefix_then_full_slow_steps(seqs[dps], T, hk_pi)
            print(
                "Per-step latent/image gap: {} DDIM steps, 2 passes + {} VAE decodes...".format(
                    T, 2 * T
                )
            )
            traj_nc_pi = ddim_collect_latent_trajectory(
                model,
                ddim_steps=T,
                eta=float(args.ddim_eta),
                scale=float(args.stable_scale),
                no_cache=True,
                slow_steps=list(range(T)),
                x_T=x_T,
                c=c,
                uc=uc,
            )
            traj_hyb_pi = ddim_collect_latent_trajectory(
                model,
                ddim_steps=T,
                eta=float(args.ddim_eta),
                scale=float(args.stable_scale),
                no_cache=False,
                slow_steps=sp_pi,
                x_T=x_T,
                c=c,
                uc=uc,
            )
            latent_gap_pi = np.zeros(T, dtype=np.float64)
            pixel_gap_pi = np.zeros(T, dtype=np.float64)
            for i in range(T):
                latent_gap_pi[i] = float(
                    torch.norm((traj_hyb_pi[i] - traj_nc_pi[i]).flatten(), p=2).cpu()
                )
            with torch.no_grad():
                for i in range(T):
                    zh = traj_hyb_pi[i].to(device)
                    zn = traj_nc_pi[i].to(device)
                    ih = model.decode_first_stage(zh)
                    inc = model.decode_first_stage(zn)
                    pixel_gap_pi[i] = float(torch.norm((ih - inc).flatten(), p=2).cpu())
            t_ax_pi = np.arange(T)
            fig_pi = plot_latent_pixel_gap_figure(
                t_ax_pi, latent_gap_pi, pixel_gap_pi, hk_pi, T
            )
            ogap = args.out_latent_image_gap_png
            if not ogap:
                ogap = str(
                    REPO / "figures" / "hybrid_latent_pixel_gap_K{}.png".format(hk_pi)
                )
            ogap_path = Path(ogap).expanduser().resolve()
            ogap_path.parent.mkdir(parents=True, exist_ok=True)
            gap_pi_pdf = (
                Path(args.out_latent_image_gap_pdf).expanduser().resolve()
                if args.out_latent_image_gap_pdf
                else None
            )
            save_figure_publication(fig_pi, ogap_path, args.dpi, gap_pi_pdf)
            plt.close(fig_pi)
            print("Wrote", ogap_path)
            if gap_pi_pdf:
                print("Wrote", gap_pi_pdf)
            feature_report["per_step_latent_l2_gap"] = latent_gap_pi.tolist()
            feature_report["per_step_decoded_pixel_l2_gap"] = pixel_gap_pi.tolist()
            feature_report["per_step_latent_image_gap_meta"] = {
                "hybrid_tail_full_from_step": hk_pi,
                "hybrid_prefix_strategy": hpre_pi,
                "ddim_steps": int(T),
            }

    # ---------- cache schedule figure (heatmap + bar) ----------
    fig_hm = plot_schedule_figure(mat, rows_display, T, n, frac_full, dps)
    out_png = Path(args.out_png).expanduser().resolve()
    sched_pdf = Path(args.out_pdf).expanduser().resolve() if args.out_pdf else None
    save_figure_publication(fig_hm, out_png, args.dpi, sched_pdf)
    plt.close(fig_hm)
    print("Wrote", out_png)
    if sched_pdf:
        print("Wrote", sched_pdf)

    report = {
        "ddim_steps": T,
        "replicate_interval": n,
        "slow_steps": seqs,
        "num_slow_steps": {k: len(v) for k, v in seqs.items()},
        "fraction_full_unet": {
            rows_report[i]: float(frac_full[i]) for i in range(len(rows_report))
        },
        "trajectory_seed": args.trajectory_seed,
        "figure_dpi": args.dpi,
    }
    if args.hybrid_tail_full_from_step is not None:
        report["hybrid_tail_full_from_step"] = int(args.hybrid_tail_full_from_step)
        report["hybrid_prefix_strategy"] = args.hybrid_prefix_strategy
    if feature_report:
        report["feature_trajectories"] = feature_report
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.out_json:
        jp = Path(args.out_json).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Wrote", jp)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

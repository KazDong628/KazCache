#!/usr/bin/env python
"""
一次性批量评估：扫描固定目录结构下「所有 model × 策略 × replicate_interval」的配对图，
汇总 LPIPS↓ SSIM↑ PSNR↑ Speedup↑ Latency(sec)↓。

**推荐流程（每个 model 先跑一次 no-cache 基线作为 ref，只需一份）：**

1. 对每个 model，用 ``reset_no_cache`` / 不做 DeepCache 的方式生成一批图，保存到::

    {eval_root}/{model}/nocache_ref/*.png

   （目录名可用 ``--nocache_ref_dirname`` 修改，亦依次尝试 ``ref`` / ``ref_nocache``。）

2. 各策略、各 interval 的加速结果放在::

    {eval_root}/{model}/interval_{N}/{strategy}/pred/*.png

   **文件名须与 nocache_ref 中完全一致**，便于像素对齐。

3. （可选）若某个组合仍自带局部 ``ref/``，则优先使用该目录覆盖全局 nocache_ref。

timing.json 放在各 ``interval_{N}/{strategy}/timing.json``（可选）。

timing.json 示例::

    {"latency_fp_sec": 2.4, "latency_sec": 0.44}

model 默认: cifar, bedroom, church, imagenet, stable
strategy 默认见 DEFAULT_STRATEGIES。会额外写出 ``eval_images_manifest.csv``（所有生成图路径）、
``eval_results_summary.md``（Markdown 表）、可选 ``eval_results.json``。

用法示例::

    python scripts/batch_eval_metrics.py \\
        --eval_root ./eval_samples \\
        --ddim_steps 100 \\
        --replicate_intervals 2,3,4,5,6,7,8,10 \\
        --out_csv ./eval_all.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "mainldm") not in sys.path:
    sys.path.insert(0, str(_REPO / "mainldm"))

# 动态加载同目录下的 eval_paired_folders（避免包名问题）
_spec = importlib.util.spec_from_file_location(
    "eval_paired_folders", str(_SCRIPTS / "eval_paired_folders.py")
)
_ep = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_ep)


DEFAULT_MODELS = ("cifar", "bedroom", "church", "imagenet", "stable")
# 与 run_and_eval_metrics / dps_interval_online 子目录名一致
DEFAULT_STRATEGIES = (
    "uniform",
    "hook_standard",
    "hook_fix_dps",
    "hook_iter_fix_dps",
    "x0_standard",
    "x0_fix_dps",
    "x0_iter_fix_dps",
)

_MANIFEST_FIELDS = [
    "model",
    "role",
    "replicate_interval",
    "strategy",
    "filename",
    "abs_path",
    "size_bytes",
]


def _collect_manifest_rows(
    eval_root: Path,
    models: list[str],
    intervals: list[int],
    strategies: list[str],
    nocache_name: str,
) -> list[dict]:
    """扫描磁盘，返回 manifest 行（不写文件）。"""
    rows_m: list[dict] = []
    for model in models:
        nd = eval_root / model / nocache_name
        if nd.is_dir():
            for p in sorted(nd.iterdir()):
                if p.is_file() and p.suffix.lower() in _IMG_EXT:
                    rows_m.append(
                        {
                            "model": model,
                            "role": "nocache_ref",
                            "replicate_interval": "",
                            "strategy": "",
                            "filename": p.name,
                            "abs_path": str(p.resolve()).replace("\\", "/"),
                            "size_bytes": p.stat().st_size,
                        }
                    )
        for n in intervals:
            for strat in strategies:
                pd = eval_root / model / "interval_{}".format(n) / strat / "pred"
                if not pd.is_dir():
                    continue
                for p in sorted(pd.iterdir()):
                    if p.is_file() and p.suffix.lower() in _IMG_EXT:
                        rows_m.append(
                            {
                                "model": model,
                                "role": "pred",
                                "replicate_interval": n,
                                "strategy": strat,
                                "filename": p.name,
                                "abs_path": str(p.resolve()).replace("\\", "/"),
                                "size_bytes": p.stat().st_size,
                            }
                        )
    return rows_m


def _write_manifest_rows(rows: list[dict], out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=_MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            out = {k: r.get(k, "") for k in _MANIFEST_FIELDS}
            w.writerow(out)


def _merge_manifest_rows(
    existing_path: Path,
    eval_root: Path,
    models_refresh: list[str],
    intervals: list[int],
    strategies: list[str],
    nocache_name: str,
) -> list[dict]:
    """保留已有 manifest 中未在本次刷新列表中的 model 行，并用磁盘扫描替换刷新 model 的行。"""
    refresh = set(models_refresh)
    kept: list[dict] = []
    if existing_path.is_file():
        for enc in ("utf-8-sig", "utf-8"):
            try:
                with open(existing_path, newline="", encoding=enc) as f:
                    for row in csv.DictReader(f):
                        if row.get("model") not in refresh:
                            kept.append({k: row.get(k, "") for k in _MANIFEST_FIELDS})
                break
            except UnicodeDecodeError:
                continue
    fresh = _collect_manifest_rows(eval_root, models_refresh, intervals, strategies, nocache_name)
    combined = kept + fresh
    combined.sort(
        key=lambda r: (
            r.get("model", ""),
            r.get("role", ""),
            str(r.get("replicate_interval", "")),
            r.get("strategy", ""),
            r.get("filename", ""),
        )
    )
    return combined


def _metrics_row_key(r: dict) -> tuple:
    m = (r.get("model") or "").strip()
    n_raw = r.get("replicate_interval", "")
    try:
        n_int = int(n_raw)
    except (TypeError, ValueError):
        n_int = n_raw
    s = (r.get("strategy") or "").strip()
    return (m, n_int, s)


def _merge_metrics_rows(
    existing_path: Path, new_rows: list[dict], fieldnames: list[str]
) -> list[dict]:
    """旧表中同 (model, replicate_interval, strategy) 的行由 new_rows 覆盖，其余行保留。"""
    merged: dict[tuple, dict] = {}
    if existing_path.is_file():
        for enc in ("utf-8-sig", "utf-8"):
            try:
                with open(existing_path, newline="", encoding=enc) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if not (row.get("model") or "").strip():
                            continue
                        k = _metrics_row_key(row)
                        merged[k] = {fn: row.get(fn, "") for fn in fieldnames}
                break
            except UnicodeDecodeError:
                continue
    for r in new_rows:
        k = _metrics_row_key(r)
        merged[k] = {fn: r.get(fn, "") for fn in fieldnames}

    model_order = {m: i for i, m in enumerate(DEFAULT_MODELS)}

    def sort_key(t: tuple) -> tuple:
        m, n, s = t
        ni = n if isinstance(n, int) else 0
        return (model_order.get(m, 99), m, ni, s)

    return [merged[k] for k in sorted(merged.keys(), key=sort_key)]


def _write_images_manifest(
    eval_root: Path,
    models: list[str],
    intervals: list[int],
    strategies: list[str],
    nocache_name: str,
    out_path: str,
) -> None:
    """列出 eval_root 下所有 nocache_ref 与各 pred 目录中的图片。"""
    rows_m = _collect_manifest_rows(eval_root, models, intervals, strategies, nocache_name)
    _write_manifest_rows(rows_m, out_path)


def _write_summary_markdown(
    rows: list[dict],
    out_path: str,
    ddim_steps: int,
    eval_root: Path,
) -> None:
    ok = [r for r in rows if r.get("status") == "ok"]
    lines = [
        "# CacheQuant 评估汇总",
        "",
        "- **生成时间**: {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "- **eval_root**: `{}`".format(str(eval_root).replace("\\", "/")),
        "- **ddim_steps**: {}".format(ddim_steps),
        "",
        "## 指标（status=ok）",
        "",
        "| model | N | strategy | LPIPS↓ | SSIM↑ | PSNR(dB)↑ | Speedup↑ | Latency(s)↓ | n_images |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ok:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r.get("model", ""),
                r.get("replicate_interval", ""),
                r.get("strategy", ""),
                r.get("lpips", ""),
                r.get("ssim", ""),
                r.get("psnr_db", ""),
                r.get("speedup", ""),
                r.get("latency_sec", ""),
                r.get("n_images", ""),
            )
        )
    lines.extend(
        [
            "",
            "## 输出文件",
            "",
            "- 指标明细（含 ref_path / pred_path）：与同目录主 CSV 一致",
            "- **eval_images_manifest.csv**：本次扫描到的全部生成图路径",
            "- **eval_results.json**：结构化结果",
            "",
        ]
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def _write_results_json(rows: list[dict], out_path: str, eval_root: Path, args) -> None:
    """将表格行转为 JSON，便于后续画图或导入。"""
    def _ser(o):
        if isinstance(o, Path):
            return str(o).replace("\\", "/")
        if isinstance(o, (int, float)) and not isinstance(o, bool):
            return o
        return o

    safe_rows = []
    for r in rows:
        safe_rows.append({k: _ser(v) for k, v in r.items()})

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "eval_root": str(eval_root).replace("\\", "/"),
        "ddim_steps": args.ddim_steps,
        "replicate_intervals": args.replicate_intervals,
        "models": args.models,
        "strategies": args.strategies,
        "rows": safe_rows,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _parse_int_list(s: str) -> list[int]:
    parts = [x.strip() for x in s.replace(";", ",").split(",") if x.strip()]
    return [int(x) for x in parts]


def _subdir_if_exists(parent: Path, names: tuple[str, ...]) -> Path | None:
    for n in names:
        p = parent / n
        if p.is_dir():
            return p
    return None


def _resolve_pred(cell: Path) -> Path | None:
    return _subdir_if_exists(cell, ("pred", "generated", "Pred"))


def _resolve_ref(
    cell: Path, eval_root: Path, model: str, nocache_primary: str
) -> tuple[Path | None, str]:
    """
    Returns (ref_dir, source_tag).
    source_tag: per_cell | nocache_global | missing
    """
    r = _subdir_if_exists(cell, ("ref", "reference", "Reference"))
    if r is not None:
        return r, "per_cell"

    tried = [nocache_primary, "nocache_ref", "ref", "ref_nocache", "nocache"]
    seen = set()
    for name in tried:
        if not name or name in seen:
            continue
        seen.add(name)
        g = eval_root / model / name
        if g.is_dir():
            return g, "nocache_global"

    return None, "missing"


def run():
    ap = argparse.ArgumentParser(description="Batch LPIPS / SSIM / PSNR / Speedup / Latency.")
    ap.add_argument(
        "--eval_root",
        type=str,
        default="./eval_samples",
        help="根目录，其下为 {model}/interval_{N}/{strategy}/",
    )
    ap.add_argument("--ddim_steps", type=int, default=100, help="仅写入表格列，不参与路径拼接。")
    ap.add_argument(
        "--replicate_intervals",
        type=str,
        default="2,3,4,5,6,7,8,10",
        help="逗号分隔的 N 列表，对应子目录 interval_{N}。",
    )
    ap.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="逗号分隔，文件夹名需与此一致。",
    )
    ap.add_argument(
        "--strategies",
        type=str,
        default=",".join(DEFAULT_STRATEGIES),
        help="逗号分隔策略子文件夹名。",
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--lpips_batch", type=int, default=8)
    ap.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])
    ap.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="默认: ./eval_matrix_ddim{steps}.csv",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="任一组合缺少 ref/pred 则退出失败。",
    )
    ap.add_argument(
        "--nocache_ref_dirname",
        type=str,
        default="nocache_ref",
        help="每 model 唯一基线图目录名：{eval_root}/{model}/{该目录}/。亦会自动尝试 ref、ref_nocache、nocache。",
    )
    ap.add_argument(
        "--manifest_csv",
        type=str,
        default=None,
        help="每张图的清单 CSV；默认 {eval_root}/eval_images_manifest.csv",
    )
    ap.add_argument(
        "--summary_md",
        type=str,
        default=None,
        help="Markdown 汇总表；默认 {eval_root}/eval_results_summary.md",
    )
    ap.add_argument(
        "--json_out",
        type=str,
        default=None,
        help="完整结果 JSON；默认 {eval_root}/eval_results.json",
    )
    ap.add_argument(
        "--excel_utf8_bom",
        action="store_true",
        help="主 CSV 使用 utf-8-sig，便于 Excel 打开不乱码",
    )
    ap.add_argument(
        "--merge_into_existing",
        action="store_true",
        help="若主 CSV / manifest / JSON 已存在：按 (model, replicate_interval, strategy) 合并，"
        "本次扫描到的模型覆盖同键旧行，其余模型行保留（便于单独补跑某一 model）。",
    )
    args = ap.parse_args()

    intervals = _parse_int_list(args.replicate_intervals)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
    eval_root = Path(args.eval_root).resolve()

    out_csv = args.out_csv
    if not out_csv:
        out_csv = str(eval_root / "eval_metrics_ddim{}.csv".format(args.ddim_steps))

    rows = []
    missing_detail: list[str] = []

    if _ep._try_import_lpips() is None:
        print("Warning: pip install lpips  （否则 LPIPS 为 NaN）", file=sys.stderr)

    for model in models:
        for n in intervals:
            for strat in strategies:
                cell = eval_root / model / "interval_{}".format(n) / strat
                ref_d, ref_src = _resolve_ref(
                    cell, eval_root, model, args.nocache_ref_dirname.strip() or "nocache_ref"
                )
                pred_d = _resolve_pred(cell)
                timing_path = cell / "timing.json"
                latency_fp, latency_run = _ep._load_timing_json(str(timing_path))

                row = {
                    "model": model,
                    "ddim_steps": args.ddim_steps,
                    "replicate_interval": n,
                    "strategy": strat,
                    "path": str(cell).replace("\\", "/"),
                    "ref_source": ref_src if ref_src != "missing" else "",
                    "ref_path": str(ref_d).replace("\\", "/") if ref_d else "",
                    "pred_path": str(pred_d).replace("\\", "/") if pred_d else "",
                    "timing_json_path": str(timing_path).replace("\\", "/")
                    if timing_path.is_file()
                    else "",
                    "latency_fp_sec": "{:.6f}".format(latency_fp)
                    if latency_fp is not None
                    else "",
                    "status": "",
                    "n_images": "",
                    "lpips": "",
                    "ssim": "",
                    "psnr_db": "",
                    "speedup": "",
                    "latency_sec": "",
                }

                if ref_d is None:
                    row["pred_path"] = ""
                    row["timing_json_path"] = ""
                    row["latency_fp_sec"] = ""
                    row["status"] = "missing_ref"
                    missing_detail.append(
                        "{} | 无 ref：请在 {} 下创建 no-cache 基线图，或在 {} 下放 ref/".format(
                            cell,
                            eval_root / model / args.nocache_ref_dirname,
                            cell,
                        )
                    )
                    rows.append(row)
                    if args.strict:
                        sys.exit(1)
                    continue

                if pred_d is None:
                    row["pred_path"] = ""
                    row["timing_json_path"] = ""
                    row["latency_fp_sec"] = ""
                    row["status"] = "missing_pred"
                    missing_detail.append("{} | 缺少 pred/（加速生成结果）".format(cell))
                    rows.append(row)
                    if args.strict:
                        sys.exit(1)
                    continue

                try:
                    m = _ep.compute_paired_folders_metrics(
                        str(ref_d),
                        str(pred_d),
                        device=args.device,
                        lpips_batch=args.lpips_batch,
                        lpips_net=args.lpips_net,
                        latency_fp_sec=latency_fp,
                        latency_run_sec=latency_run,
                    )
                except Exception as e:
                    row["status"] = "error: {}".format(e)
                    rows.append(row)
                    print("FAIL {}: {}".format(cell, e), file=sys.stderr)
                    if args.strict:
                        sys.exit(1)
                    continue

                row["status"] = "ok"
                row["n_images"] = m["n_images"]
                row["lpips"] = "{:.6f}".format(m["lpips_mean"])
                row["ssim"] = "{:.6f}".format(m["ssim_mean"])
                row["psnr_db"] = "{:.4f}".format(m["psnr_mean"])
                if m.get("speedup") is not None:
                    row["speedup"] = "{:.6f}".format(m["speedup"])
                if m.get("latency_sec") is not None:
                    row["latency_sec"] = "{:.6f}".format(m["latency_sec"])
                rows.append(row)

    fieldnames = [
        "model",
        "ddim_steps",
        "replicate_interval",
        "strategy",
        "ref_source",
        "ref_path",
        "pred_path",
        "timing_json_path",
        "latency_fp_sec",
        "status",
        "n_images",
        "lpips",
        "ssim",
        "psnr_db",
        "speedup",
        "latency_sec",
        "path",
    ]

    if args.merge_into_existing:
        rows_out = _merge_metrics_rows(Path(out_csv), rows, fieldnames)
    else:
        rows_out = rows

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    enc = "utf-8-sig" if args.excel_utf8_bom else "utf-8"
    with open(out_csv, "w", newline="", encoding=enc) as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            out_row = {k: r.get(k, "") for k in fieldnames}
            w.writerow(out_row)

    manifest_csv = args.manifest_csv or str(eval_root / "eval_images_manifest.csv")
    summary_md = args.summary_md or str(eval_root / "eval_results_summary.md")
    json_out = args.json_out or str(eval_root / "eval_results.json")

    nocache_nm = args.nocache_ref_dirname.strip() or "nocache_ref"
    if args.merge_into_existing:
        merged_m = _merge_manifest_rows(
            Path(manifest_csv), eval_root, models, intervals, strategies, nocache_nm
        )
        _write_manifest_rows(merged_m, manifest_csv)
    else:
        _write_images_manifest(
            eval_root,
            models,
            intervals,
            strategies,
            nocache_nm,
            manifest_csv,
        )
    _write_summary_markdown(rows_out, summary_md, args.ddim_steps, eval_root)
    _write_results_json(rows_out, json_out, eval_root, args)

    print("Wrote manifest:", manifest_csv)
    print("Wrote summary :", summary_md)
    print("Wrote JSON    :", json_out)

    n_ok = sum(1 for r in rows_out if r.get("status") == "ok")
    n_skip = len(rows_out) - n_ok
    print("Wrote", out_csv, "rows:", len(rows_out), " ok:", n_ok, " skipped:", n_skip)
    if n_skip:
        print(
            "\n提示：并非程序报错。Skipped 表示未找到配对目录。"
            "请先在每个 model 下准备 no-cache 基线目录（默认 eval_samples/<model>/nocache_ref/），"
            "再在 interval_N/strategy/pred/ 放入同名加速结果图。\n",
            file=sys.stderr,
        )
        for line in missing_detail[:12]:
            print(" ", line, file=sys.stderr)
        if len(missing_detail) > 12:
            print("  ... 另有 {} 条，见 CSV status 列".format(len(missing_detail) - 12), file=sys.stderr)

    # 终端简表（仅 ok）
    ok = [r for r in rows_out if r.get("status") == "ok"]
    print("\n{:12} {:>4} {:14} {:>8} {:>8} {:>10} {:>10} {:>10}".format(
        "model", "N", "strategy", "LPIPS↓", "SSIM↑", "PSNR↑", "Speed↑", "Lat↓"
    ))
    for r in ok:
        print(
            "{:12} {:4d} {:14} {:>8} {:>8} {:>10} {:>10} {:>10}".format(
                r["model"][:12],
                int(r["replicate_interval"]),
                r["strategy"][:14],
                r["lpips"][:8],
                r["ssim"][:8],
                r["psnr_db"][:10],
                (r["speedup"] or "-")[:10],
                (r["latency_sec"] or "-")[:10],
            )
        )


if __name__ == "__main__":
    run()

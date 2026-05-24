# GitHub release package manifest

This folder (`_github_release/`) is a **standalone snapshot** for publishing to GitHub.  
The original project tree is **not modified** — only this directory is created/copied.

## Included (~263 source files, ~38 MB)

| Path | Role |
|------|------|
| `mainldm/` | LDM / Stable Diffusion: modified `ldm/`, configs, prompts, calibration & fixDPS scripts |
| `mainddpm/` | DDPM / CIFAR DeepCache pipeline |
| `quant/` | Shared quantization, Fisher DPS, history-aware scheduling |
| `scripts/` | End-to-end eval, visualization, online DPS orchestration |
| `error_dec/` | DEC (error compensation) per dataset |
| `mainldm_origin/` | Original-paper DPS baseline for comparison |
| `taming-transformers-master/` | Vendored taming (VQGAN); **`data/` excluded** |
| `CLIP-main/` | Vendored CLIP text encoder |
| `assets/` | README figures (overview, samples, performance) |
| `README.md`, `environment.yaml`, `LICENSE`, `.gitignore` | Project metadata |
| `calibration/`, `figures/` | Empty placeholders for runtime outputs |
| `docs/WORKFLOW.md` | Sanitized reproduction guide |

## Excluded (keep local / download separately)

| Category | Examples |
|----------|----------|
| **Weights** | `mainldm/models/ldm/*.ckpt`, `first_stage_models/` |
| **Calibration outputs** | `calibration/*.pth` |
| **Eval runs** | `eval_samples_v2/`, `eval_samples_stable*/`, `_compare_origin/` |
| **Generated figures** | `figures/*.png`, `eval_matrix*.csv` |
| **Caches & secrets** | `my_hug_cache/`, HF tokens, machine-specific paths |
| **Backups / old versions** | `备份/`, `版本1/` |
| **Build artifacts** | `__pycache__/`, `*.egg-info/` |
| **Lab notebook (raw)** | `实验笔记.md` (contains tokens; use `docs/WORKFLOW.md` instead) |
| **taming sample data** | `taming-transformers-master/data/` (~123 MB) |
| **Exploratory notebooks** | `mainddpm/*.ipynb` |

## README path corrections

| README says | Use instead |
|-------------|-------------|
| `./err_add/...` | `./error_dec/...` |
| `./src/taming-transformers` | `./taming-transformers-master` |
| `sample_cachequant_imagenet_predadd.py` | Not in this snapshot; use `fixDPS_cachequant_*.py` + `scripts/run_and_eval_metrics.py` workflow |

## Suggested first push

```bash
cd _github_release
git init
git add .
git commit -m "Initial public release: CacheQuant source code"
# git remote add origin <your-repo-url>
# git push -u origin main
```

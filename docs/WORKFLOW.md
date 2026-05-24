# CacheQuant workflow (GitHub release)

Sanitized reproduction guide. For paper citation and overview, see root `README.md`.

## 1. Environment

```bash
conda env create -f environment.yaml
conda activate cachequant

pip install -e ./mainldm
pip install -e ./taming-transformers-master
pip install -e ./CLIP-main
pip install lpips invisible-watermark
```

## 2. Pretrained weights

Place checkpoints under `mainldm/models/` (see `mainldm/models/README.md`).

For baseline comparison scripts in `mainldm_origin/`, symlink or copy the same `models/` directory:

```bash
ln -s ../mainldm/models mainldm_origin/models
```

## 3. DPS calibration modes

| Mode | Flag | Description |
|------|------|-------------|
| Standard DPS | `--dps_mode standard` | Fisher-based cache schedule |
| FixDPS | `--dps_mode fix_dps` | Prefix-anchored fix schedule |
| IterFixDPS | `--dps_mode iter_fix_dps` | Iterative prefix refinement |

Common flags: `--dps_steps`, `--ddim_steps 100`, `--replicate_interval N`, `--prefix_anchor_count K`.

Example (Stable Diffusion, FixDPS):

```bash
python mainldm/sample_cachequant_stable_cali.py \
  --ddim_steps 100 --replicate_interval 2 \
  --dps_steps --dps_mode fix_dps --prefix_anchor_count 2
```

Dedicated entry points: `fixDPS_cachequant_*.py`, `iterDPS_cachequant_*.py`.

## 4. Evaluation

All models (bedroom, church, imagenet, stable):

```bash
bash scripts/eval_all_models.sh
```

Single model:

```bash
python scripts/run_and_eval_metrics.py \
  --eval_root ./eval_samples \
  --ddim_steps 100 \
  --replicate_intervals 2 \
  --models stable \
  --calibration_dir ./calibration \
  --prefix_anchor_count 2
```

CIFAR (DDPM):

```bash
python scripts/batch_eval_metrics.py \
  --eval_root ./eval_samples \
  --ddim_steps 100 \
  --replicate_intervals 2,3,4,5,6,7,8,10 \
  --models cifar
```

## 5. Visualization

Cache schedule + denoiser trajectory (Stable Diffusion):

```bash
python scripts/visualize_stable_cache_paths.py \
  --ddim_steps 100 \
  --replicate_interval 2 \
  --dpi 300 \
  --out_png ./figures/cache_schedule.png \
  --out_curves_png ./figures/feature_trajectories.png \
  --out_json ./figures/report_schedule.json
```

- Panel (a): step-wise \(\|o_t^{\mathrm{method}} - o_t^{\mathrm{nocache}}\|_2\) (ε deviation)
- Panel (b): \(\|o_t - o_{t-1}\|_2\)

## 6. DEC (error compensation)

Scripts live under `error_dec/` (README historically referred to `err_add/`):

```bash
python error_dec/imagenet/imagenet_dec.py --error cache
python error_dec/imagenet/imagenet_dec.py --error quant
```

Analogous scripts exist for `bedroom/`, `church/`, `stable/`, `cifar/`.

## 7. Baseline comparison (original DPS)

```bash
python mainldm_origin/DPS_stable_cali.py --dps_steps --ddim_steps 100 --replicate_interval 2
python scripts/dps_uniform_compare.py both --model stable --eval_root ./_compare_origin/eval_dps_uniform \
  --num_samples 32 --ddim_steps 100 --replicate_interval 2
```

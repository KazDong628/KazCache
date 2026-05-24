# Pretrained model weights (not included in GitHub release)

Download LDM / Stable Diffusion checkpoints into this directory before running experiments.

## Layout

```
models/
├── ldm/                    # LDM & SD UNet checkpoints
│   ├── cin256-v2/          # ImageNet LDM (cin256-v2)
│   ├── stable-diffusion-v1/
│   └── ...
└── first_stage_models/     # VAE / first-stage autoencoders
```

## Download

1. Follow [latent-diffusion model zoo](https://github.com/CompVis/latent-diffusion#model-zoo) and [stable-diffusion weights](https://github.com/CompVis/stable-diffusion#weights).
2. Or use the helper scripts:

```bash
cd mainldm
bash scripts/download_models.sh
bash scripts/download_first_stages.sh
```

3. ImageNet LDM (cin256-v2) Google Drive link is also given in the root `README.md`.

> **Note:** Weights are large (multi-GB). They are intentionally excluded from the Git repository.

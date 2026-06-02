# SigLIP relative-bias × modality-gap experiment

A from-scratch SigLIP training + evaluation prototype to test whether the
**relative bias** `b_rel` controls the **modality gap** in a real trained model,
following *Global Minimizers of Sigmoid Contrastive Loss* (arXiv:2509.18552).

**TL;DR of the science** — the paper's "relative bias" `b_rel = b/t` is a
reparameterization of SigLIP's existing learnable bias, not a new term. The
testable prediction (Thm 3.6) is that a modality gap exists **iff `m > |b_rel|`**
(`m` = achievable margin). This repo trains a sweep of models with `b_rel`
**frozen** at increasing magnitudes and measures whether the gap collapses once
`|b_rel|` exceeds the margin. **Read `docs/EXPERIMENT_PLAN.md` first** — it
explains every decision and assumption.

## Layout

```
src/loss.py              RB-SigLIP sigmoid loss; explicit, freezable b_rel;
                         distributed all-gather of negatives.
src/model.py             ViT image tower (timm SigLIP) + from-scratch text tower.
src/data.py              WebDataset (CC3M/CC12M) loader + SigLIP tokenizer +
                         synthetic dataset for smoke testing.
src/train.py             DDP + bf16 training loop. The --b-rel / --freeze-b-rel
                         flags are the experiment knob.
src/eval_modality_gap.py All gap metrics: centroid gap, RMG, linear/perceptron
                         separability, empirical m & b_rel, the user's percentile
                         metric, zero-shot acc.
scripts/download_cc12m.sh, download_cc3m.sh   img2dataset -> webdataset shards.
scripts/run_sweep.sh     Train baseline + frozen-b_rel sweep, then eval all.
scripts/collate_results.py  Per-run eval.json -> sweep_summary.csv.
assets/                  ImageNet-1k class names (1000) + CLIP prompt templates (80).
tests/test_loss_math.py  Pure-python (no torch) check of the loss formula & the
                         |b_rel|<m gap condition.
```

## Quickstart

```bash
pip install -r requirements.txt                 # + CUDA torch for your driver

# Validate the loss math anywhere (no GPU/torch needed):
python3 tests/test_loss_math.py

# Smoke-test the entire train loop with synthetic data (CPU ok):
python3 src/train.py --synthetic --config S16 --global-batch 64 --steps 20 --out runs/smoke

# Real run (4x H200): download data, then sweep + evaluate:
CC12M_TSV=/data/cc12m/cc12m.tsv OUT_DIR=/data/cc12m/shards bash scripts/download_cc12m.sh
DATA='/data/cc12m/shards/{00000..00999}.tar' DATASET_SIZE=10000000 \
  IMAGENET_VAL=/data/imagenet/val bash scripts/run_sweep.sh
cat runs/sweep_summary.csv
```

## The experiment knob

| Run | Flags | Meaning |
|---|---|---|
| baseline | `--b-rel 1.0 --learn-b-rel` | standard SigLIP, `b_rel` learnable (→ small natural value) |
| sweep | `--b-rel X --freeze-b-rel` | `b_rel` frozen at X; test `m > |b_rel|` |

Expected result if the theory holds in a real model: in `sweep_summary.csv`,
`perceptron_separable` flips `True → False` and `logistic_separability_acc`
falls toward 0.5 as `frozen_b_rel` crosses the measured `empirical_margin_m`.

## Hardware

Designed for 4× H200. Global batch 8192 (4×2048), ViT-S/16, bf16. One sweep
(7 models, a few epochs of CC12M each) is the intended scope. Use `--config B16`
for a confirmatory larger-model / larger-margin run.

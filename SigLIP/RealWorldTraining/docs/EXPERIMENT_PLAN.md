# Testing whether relative bias changes the modality gap in real SigLIP models

**Goal.** Empirically test, in a *trained-from-scratch* SigLIP model, the central
prediction of *Global Minimizers of Sigmoid Contrastive Loss*
(Bangachev, Bresler, Noman, Polyanskiy, 2025; arXiv:2509.18552): a **modality
gap** — image and text embeddings being linearly separable through the origin —
exists **iff the achievable margin `m` exceeds the relative bias magnitude `|b_rel|`**.

---

## 0. The single most important conceptual point (read first)

The paper's **relative bias is not a new loss term.** It is a reparameterization
of SigLIP's *existing* learnable bias `b`:

```
b_rel = b / t          (t = inverse temperature)
```

The RB-Sig loss (`logit = t·(sim − b_rel)`) is *mathematically identical* to
standard SigLIP (`logit = t·sim + b`, with `b = −t·b_rel`). At any fixed point
they are the same loss. So you **cannot** test "add relative bias vs. don't" —
there is nothing to add. What you *can* do, and what this experiment does, is
**control `b_rel` as a hyperparameter**: freeze it at a chosen value, train, and
measure the resulting modality gap. The theory predicts a sharp transition: the
gap is present while `|b_rel| < m` and collapses once `|b_rel| ≥ m`.

Real released SigLIP checkpoints all sit deep in the `|b_rel| ≪ m` regime
(`b_rel ≈ −0.1`, `m` larger), which is *why they all show the gap*. To see the
gap **change**, we must push `|b_rel|` up toward and past the achievable `m` — a
regime no released model occupies. That is the experiment.

> Sign convention used in the code: the loss is
> `−log σ(z·t·(cos(x,y) − b_rel))`, `z = +1` on matched pairs, `−1` otherwise.
> The decision boundary sits at `cos(x,y) = b_rel`. Standard SigLIP init
> (`t = 10`, `b = −10`) corresponds to `b_rel = +1.0`; a learnable `b_rel`
> descends toward a small value during training. `m`/`b_rel` are reported in this
> convention. (The paper writes `b_rel = b/t`; with the DeepMind sign that is the
> negative of the code's `b_rel`. Only the **magnitude** matters for `|b_rel| < m`,
> so conclusions are convention-independent.)

---

## 1. Hypothesis and falsification

**H1 (main).** Freeze `b_rel` at increasing magnitudes `{0.0, 0.1, 0.2, 0.3, 0.5, 0.7}`.
For small `|b_rel|` the model trains to a configuration with margin `m > |b_rel|`
and the modality gap is present (perceptron separates image vs. text embeddings
with ~0 error; logistic modality-classifier accuracy ≈ 100%; centroid gap large).
As `|b_rel|` grows past the achievable margin `m*` (a capacity set by embedding
dimension + data), the gap **collapses** (perceptron error rises; logistic
accuracy → ~50%; centroid gap shrinks).

**Falsified if:** the gap metrics are flat across the whole `b_rel` sweep, i.e.
the modality gap is insensitive to `b_rel`.

**Baseline run.** One model with *learnable* `b_rel` (= standard SigLIP). Expect
it to converge to small `b_rel` and exhibit the gap — anchoring "natural" values.

---

## 2. What gets measured (eval, per run)

Computed on ImageNet-val image embeddings + per-class prompt-ensembled text
embeddings (all L2-normalized). See `src/eval_modality_gap.py`.

| Metric | Definition | Gap present | Gap closed |
|---|---|---|---|
| **Centroid gap** | ‖mean(img) − mean(txt)‖ (Liang et al. 2022) | large (~0.5–0.8) | small |
| **Relative Modality Gap** | scale-normalized centroid dist (2404.07983) | → 1 | → 0 |
| **Logistic separability** | test acc of a linear image-vs-text classifier | ≈ 1.0 | ≈ 0.5 |
| **Perceptron separable** | does a through-origin hyperplane perfectly split modalities? (the test in 2509.18552 Fig. 3) | True | False |
| **Empirical margin `m`** | (p5 same-class − p95 diff-class cos)/2 | > \|b_rel\| | ≤ \|b_rel\| |
| **Empirical `b_rel`** | (p5 same-class + p95 diff-class cos)/2 | small | large |
| **User percentile metric** | p5(same-label img-txt cos) > p95(diff-label img-txt cos)? | True | may flip |
| **Zero-shot top-1** | sanity that the model learned anything | should be > chance | — |

**On the user's custom metric** ("bottom 5% of same-label pairs' dot product vs
top 5% of different-label pairs"). Instantiated **cross-modally**: same-label = an
image and its own class's text; different-label = an image and another class's
text. This is exactly the paper's own `m`/`b_rel` extraction (p5 of positives,
p95 of negatives), so it does double duty:
`m_emp = (p5_pos − p95_neg)/2`, `b_rel_emp = (p5_pos + p95_neg)/2`.
**Caveat to keep in mind:** as literally stated this is a *class-separability /
retrieval-robustness* metric, which is related to but **not identical** to the
modality gap (you can have a huge gap *and* perfect class separability — released
CLIP/SigLIP do). That is why it is reported **alongside** the true gap metrics
(centroid distance, linear separability), not as a substitute.

---

## 3. Model, data, recipe (and why)

**Model.** ViT-S/16 SigLIP image tower (timm `vit_small_patch16_siglip_224`,
MAP-pool head, ~22M params) + a from-scratch 12-layer bidirectional text
Transformer (width 384, last-token pool), shared embed dim 384, 224px. Small
enough to run the **7-run sweep quickly** on 4×H200; large enough to be a real
model. A `B16` config (ViT-B/16, dim 768, matching the public reference) is
available for a confirmatory run.

**Data.** **CC12M** (~10M live image-text pairs) downloaded to WebDataset shards
via `img2dataset`. WebLI (SigLIP's original ~10B set) is proprietary and
unavailable. CC3M (~2.7M) is provided as a faster option for first iteration. We
do **not** need SOTA accuracy — only enough training for the gap to form and `t`,
`m` to stabilize. (The SigLIP paper shows the sigmoid loss already works well at
modest batch sizes; the gap forms regardless of dataset scale.)

**Recipe** (per `src/train.py` defaults). AdamW (β1=0.9, β2=0.95, wd=1e-4),
peak LR 1e-3, linear warmup (~3% of steps) → cosine decay, grad clip 1.0, bf16
autocast, global batch 8192 (4×2048 on 4×H200), ~5 epochs over CC12M. Inverse
temperature `t` learnable, init 10 (logit `log 10`); `b_rel` frozen per run (or
learnable for the baseline).

**Distributed loss.** The SigLIP loss needs negatives from the *global* batch.
We all-gather embeddings across ranks with gradient routing and compute the full
N×N sigmoid loss (N = 8192). At dim 384 the N×N matrix is ~0.25 GB — trivial on
H200. For batches ≫ 16k, switch to the chunked/ring-permute loss (OpenCLIP
`SigLipLoss(dist_impl='bidir')`); noted at the call site in `src/loss.py`.

---

## 4. Key decisions made on your behalf (and their rationale)

1. **Experiment = frozen-`b_rel` sweep, not "add a bias."** Forced by the math
   (Section 0): relative bias is a reparameterization, so the only meaningful
   manipulation is controlling its value. The sweep directly probes Theorem 3.6's
   `m > |b_rel|` boundary in a real trained model.
2. **Sweep range `{0.0 … 0.7}`.** Natural `|b_rel| ≈ 0.1`; the achievable margin
   `m` for a small model is expected in the ~0.2–0.5 range, so the sweep brackets
   the predicted transition. **You may need to extend the top end** (e.g. 0.9,
   1.1) if `m` turns out large and the gap hasn't closed by 0.7 — the eval prints
   `m_emp` so you can see where the boundary is and adjust.
3. **ViT-S/16 + CC12M.** Speed/realism trade-off for a 7-run sweep. Swap to
   `--config B16` and/or CC3M as needed.
4. **Text tower trained from scratch, last-real-token pooling with a padding
   mask.** Faithful SigLIP uses no padding mask and pools the literal last
   position (index 63). The masked, last-real-token variant here is cleaner and
   the gap conclusions do not hinge on it; documented as a minor deviation.
5. **Global batch 8192, all-gather loss.** Sufficient negatives for the gap to
   form; far simpler than ring-permute and exact at this scale.
6. **Eval on ImageNet-val with CLIP's 1000 class names + 80 prompt templates.**
   Gives labels for the same/diff-class percentile metric and a zero-shot sanity
   number for free.
7. **`b_rel` swept on the positive side** for clarity (boundary at `cos = b_rel`).
   The theory is symmetric in sign; magnitude is what matters.

---

## 5. How to run

```bash
# 0. Install (on the cluster)
pip install -r requirements.txt          # + a CUDA torch build for your driver

# 1. Data (once)
CC12M_TSV=/data/cc12m/cc12m.tsv OUT_DIR=/data/cc12m/shards bash scripts/download_cc12m.sh

# 2. Smoke test the loop with zero data (any machine)
python3 src/train.py --synthetic --config S16 --global-batch 64 --steps 20 --out runs/smoke

# 3. Full sweep on 4x H200 (trains 7 models, then evaluates each)
DATA='/data/cc12m/shards/{00000..00999}.tar' DATASET_SIZE=10000000 \
IMAGENET_VAL=/data/imagenet/val bash scripts/run_sweep.sh

# 4. Read the result
cat runs/sweep_summary.csv
```

**Expected headline result if H1 holds:** in `runs/sweep_summary.csv`,
`perceptron_separable` flips True→False and `logistic_separability_acc` falls
toward 0.5 as `frozen_b_rel` crosses `empirical_margin_m`; `centroid_gap` drops
across the same threshold. That transition, in a real trained model, is the
real-world confirmation of the paper's `m > |b_rel|` modality-gap criterion.

---

## 6. Caveats / things to watch

- **`t` is still learnable** in every run; only `b_rel` is frozen. If you also
  want to isolate temperature effects, add `--freeze-t`.
- **Frozen large `b_rel` can slow convergence** (the loss starts far from a
  constellation centered at that boundary). Watch the loss curve; extend epochs
  if a high-`b_rel` run hasn't plateaued.
- **`m` is a capacity, not a constant.** It grows with embedding dimension
  (paper: Pearson r≈0.95 with d). The `B16` (dim 768) model will have a larger
  `m`, so its gap closes at a larger `b_rel` than `S16` (dim 384) — a nice
  secondary prediction you can check by running both configs.
- **Link rot** in CC12M/CC3M (10–30% of URLs dead) is expected and harmless for
  this purpose.
- The user (Iliyas Noman) is an author of 2509.18552, so the theoretical framing
  here should match their intent; flag any divergence.
```

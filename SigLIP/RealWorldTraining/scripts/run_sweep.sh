#!/usr/bin/env bash
# Train the full relative-bias sweep on 4x H200, then evaluate the modality gap
# for each run. This is the core experiment.
#
# Hypothesis (arXiv:2509.18552, Thm 3.6): a modality gap (image vs text embeddings
# linearly separable through the origin) exists iff the achievable margin m exceeds
# |b_rel|. As we FREEZE b_rel at larger magnitudes, once |b_rel| > m the gap should
# collapse (perceptron no longer separates; logistic acc -> ~0.5; centroid gap drops).
#
# Edit the paths/sizes for your cluster.
set -euo pipefail

DATA="${DATA:-/data/cc12m/shards/{00000..00999}.tar}"
DATASET_SIZE="${DATASET_SIZE:-10000000}"
IMAGENET_VAL="${IMAGENET_VAL:-/data/imagenet/val}"
CONFIG="${CONFIG:-S16}"
GLOBAL_BATCH="${GLOBAL_BATCH:-8192}"
EPOCHS="${EPOCHS:-5}"
NPROC="${NPROC:-4}"
RUNROOT="${RUNROOT:-runs}"
ASSETS="$(cd "$(dirname "$0")/.." && pwd)/assets"

# Frozen b_rel sweep values. Natural trained b_rel is small (~ -0.1, gap present).
# We sweep the magnitude up to push past the achievable margin and close the gap.
# Sign note: the boundary sits at cosine = b_rel; large magnitude (either sign)
# breaks the |b_rel| < m condition. We sweep positive magnitudes for clarity.
BREL_VALUES=(0.0 0.1 0.2 0.3 0.5 0.7)

# --- 1. Baseline: standard SigLIP with LEARNABLE b_rel (natural value) ---
echo "=== Training baseline (learnable b_rel) ==="
torchrun --standalone --nproc_per_node="$NPROC" src/train.py \
    --data "$DATA" --dataset-size "$DATASET_SIZE" \
    --config "$CONFIG" --global-batch "$GLOBAL_BATCH" --epochs "$EPOCHS" \
    --b-rel 1.0 --learn-b-rel \
    --out "$RUNROOT/baseline_learnable"

# --- 2. Frozen-b_rel sweep ---
for BR in "${BREL_VALUES[@]}"; do
    echo "=== Training frozen b_rel=$BR ==="
    torchrun --standalone --nproc_per_node="$NPROC" src/train.py \
        --data "$DATA" --dataset-size "$DATASET_SIZE" \
        --config "$CONFIG" --global-batch "$GLOBAL_BATCH" --epochs "$EPOCHS" \
        --b-rel "$BR" --freeze-b-rel \
        --out "$RUNROOT/brel_${BR}"
done

# --- 3. Evaluate modality gap for every run ---
echo "=== Evaluating modality gap ==="
for RUN in "$RUNROOT/baseline_learnable" "${BREL_VALUES[@]/#/$RUNROOT/brel_}"; do
    echo "--- eval $RUN ---"
    python3 src/eval_modality_gap.py \
        --ckpt "$RUN/final.pt" --config "$CONFIG" \
        --imagenet-val "$IMAGENET_VAL" \
        --classnames "$ASSETS/imagenet_classnames.json" \
        --templates "$ASSETS/openai_templates.json" \
        --max-images 25000 \
        --out "$RUN/eval.json"
done

# --- 4. Collate the sweep into one table ---
python3 scripts/collate_results.py --runroot "$RUNROOT" --out "$RUNROOT/sweep_summary.csv"
echo "Sweep complete. See $RUNROOT/sweep_summary.csv"

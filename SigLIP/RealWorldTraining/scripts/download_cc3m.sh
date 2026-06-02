#!/usr/bin/env bash
# Download CC3M (Conceptual Captions 3M) into WebDataset shards via img2dataset.
# ~2.7M live pairs after link rot, ~300-400 GB at 224px. Fastest option to
# iterate on the modality-gap behavior.
#
# Get the TSV from https://github.com/google-research-datasets/conceptual-captions
# (Train_GCC-training.tsv has: caption \t url  -- note column order differs from CC12M!)
set -euo pipefail

CC3M_TSV="${CC3M_TSV:-/data/cc3m/Train_GCC-training.tsv}"
OUT_DIR="${OUT_DIR:-/data/cc3m/shards}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
PROCESSES="${PROCESSES:-16}"
THREADS="${THREADS:-64}"

mkdir -p "$OUT_DIR"

# CC3M training TSV is: caption <tab> url  (no header).
if [ ! -f "${OUT_DIR}/_cc3m_with_header.tsv" ]; then
  echo -e "caption\turl" > "${OUT_DIR}/_cc3m_with_header.tsv"
  cat "$CC3M_TSV" >> "${OUT_DIR}/_cc3m_with_header.tsv"
fi

img2dataset \
  --url_list "${OUT_DIR}/_cc3m_with_header.tsv" \
  --input_format tsv \
  --url_col url \
  --caption_col caption \
  --output_format webdataset \
  --output_folder "$OUT_DIR" \
  --processes_count "$PROCESSES" \
  --thread_count "$THREADS" \
  --image_size "$IMAGE_SIZE" \
  --resize_mode keep_ratio \
  --resize_only_if_bigger True \
  --encode_quality 90 \
  --number_sample_per_shard 10000 \
  --enable_wandb False

echo "Done. Shards in $OUT_DIR."

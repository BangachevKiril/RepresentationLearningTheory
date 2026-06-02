#!/usr/bin/env bash
# Download CC12M (Conceptual Captions 12M) into WebDataset .tar shards via
# img2dataset. ~10M live pairs after link rot, ~0.7-1 TB at 224px.
#
# Step 1: get the CC12M url+caption TSV (image_url \t caption).
#   The canonical file is cc12m.tsv from Google's conceptual-captions repo:
#   https://github.com/google-research-datasets/conceptual-12m
#   Download cc12m.tsv (it lists URL <tab> caption) and point CC12M_TSV at it.
#
# Step 2: run this script. Adjust OUT_DIR and PROCESSES/THREADS to your box.
set -euo pipefail

CC12M_TSV="${CC12M_TSV:-/data/cc12m/cc12m.tsv}"
OUT_DIR="${OUT_DIR:-/data/cc12m/shards}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
PROCESSES="${PROCESSES:-16}"
THREADS="${THREADS:-64}"

mkdir -p "$OUT_DIR"

# img2dataset expects --url_col / --caption_col; the TSV has no header, so we
# pass column indices via a small reformat to a 2-col file with a header.
if [ ! -f "${OUT_DIR}/_cc12m_with_header.tsv" ]; then
  echo -e "url\tcaption" > "${OUT_DIR}/_cc12m_with_header.tsv"
  cat "$CC12M_TSV" >> "${OUT_DIR}/_cc12m_with_header.tsv"
fi

img2dataset \
  --url_list "${OUT_DIR}/_cc12m_with_header.tsv" \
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

echo "Done. Shards in $OUT_DIR (pattern like {00000..NNNNN}.tar)."
echo "Count shards:  ls $OUT_DIR/*.tar | wc -l"

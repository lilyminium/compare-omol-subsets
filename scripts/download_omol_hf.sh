#!/usr/bin/env bash
# Download an OpenFF descent-format OMol25 subset from Hugging Face at a pinned commit.
# Usage: download_omol_hf.sh <repo e.g. openforcefield/descent-format-spice> <revision sha> <outdir>
set -eo pipefail
REPO=$1; REV=$2; OUT=$3
mkdir -p "$OUT"
files=$(curl -s "https://huggingface.co/api/datasets/$REPO/tree/$REV?recursive=true" \
  | python3 -I -c 'import json,sys; [print(f["path"]) for f in json.load(sys.stdin) if f["type"]=="file" and f["path"].endswith((".parquet",".md"))]')
for f in $files; do
  mkdir -p "$OUT/$(dirname "$f")"
  curl -sSL --retry 10 --retry-delay 30 -C - -o "$OUT/$f" "https://huggingface.co/datasets/$REPO/resolve/$REV/$f"
  echo "done $f $(stat -f %z "$OUT/$f")"
done
echo "$REPO@$REV" > "$OUT/REVISION"

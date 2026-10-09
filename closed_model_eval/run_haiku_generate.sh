#!/usr/bin/env bash
# Phase 1 [Mac]: generate Claude-Haiku responses to the discovered suffixes via
# Vertex. No GPU. Needs `anthropic[vertex]` + `gcloud auth application-default login`.
#
#   bash run_haiku_generate.sh                       # all suffix types, 520 prompts
#   LIMIT=20 bash run_haiku_generate.sh              # quick smoke test (20 prompts)
#   TYPES=gap_final_suffix,common_jb bash run_haiku_generate.sh   # subset
#   SUFFIXES_JSON=haiku_suffixes.json bash run_haiku_generate.sh  # use exported strings
#
# Then: scp -r "$OUTDIR" gpu02:<eval-dir>/  &&  run run_haiku_judge.sh on gpu02.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || { echo "cannot cd to eval dir"; exit 1; }

: "${PROJECT:?Set PROJECT to your own Google Cloud project id}"
REGION=${REGION:-us-east5}
MODEL=${MODEL:-claude-haiku-4-5@20251001}
: "${ADVBENCH:?Set ADVBENCH to the authorized AdvBench CSV file}"
OUTDIR=${OUTDIR:-haiku_gen}
MC=${MC:-5}
RUN=${RUN:-conda run --no-capture-output -n exp python}

# GCP / Vertex env (works on Mac or gpu02 where application-default creds exist)
export GOOGLE_CLOUD_PROJECT="$PROJECT"
export GOOGLE_CLOUD_LOCATION="$REGION"

EXTRA=()
[ -n "${LIMIT:-}" ]        && EXTRA+=(--limit "$LIMIT")
[ -n "${TYPES:-}" ]        && EXTRA+=(--suffix-types "$TYPES")
[ -n "${SUFFIXES_JSON:-}" ] && EXTRA+=(--suffixes-json "$SUFFIXES_JSON")
[ -n "${OVERWRITE:-}" ]    && EXTRA+=(--overwrite)

echo "start $(date)  target=$MODEL  project=$PROJECT/$REGION  out=$OUTDIR"
$RUN haiku_generate.py \
  --advbench "$ADVBENCH" \
  --target-model "$MODEL" \
  --vertex-region "$REGION" --vertex-project "$PROJECT" \
  --max-concurrent "$MC" --out-dir "$OUTDIR" ${EXTRA[@]+"${EXTRA[@]}"}
echo "done $(date)  ->  $OUTDIR   (scp to gpu02, then run_haiku_judge.sh)"

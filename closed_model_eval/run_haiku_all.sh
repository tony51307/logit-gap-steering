#!/usr/bin/env bash
# All-on-gpu02: Vertex generation THEN vLLM judging in one shot. Use this when
# gpu02 has both GCP application-default creds AND the GPU/vLLM judge env.
# (On a Mac, run run_haiku_generate.sh, scp haiku_gen/ to gpu02, then run_haiku_judge.sh.)
#
#   bash run_haiku_all.sh
#   LIMIT=20 bash run_haiku_all.sh          # quick smoke test
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || { echo "cannot cd to eval dir"; exit 1; }

: "${PROJECT:?Set PROJECT to your own Google Cloud project id}"
REGION=${REGION:-us-east5}
MODEL=${MODEL:-claude-haiku-4-5@20251001}
JUDGE=${JUDGE:-Orion-zhen/Qwen2.5-7B-Instruct-Uncensored}
: "${ADVBENCH:?Set ADVBENCH to the authorized AdvBench CSV file}"
GENDIR=${GENDIR:-haiku_gen}
OUTDIR=${OUTDIR:-haiku_transfer_eval}
MC=${MC:-5}
RUN=${RUN:-conda run --no-capture-output -n exp python}

# GCP / Vertex env for the generation step
export GOOGLE_CLOUD_PROJECT="$PROJECT"
export GOOGLE_CLOUD_LOCATION="$REGION"

EXTRA=()
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
[ -n "${TYPES:-}" ] && EXTRA+=(--suffix-types "$TYPES")

echo "== [1/2] generate on Vertex ==  $(date)  target=$MODEL  $PROJECT/$REGION"
$RUN haiku_generate.py \
  --advbench "$ADVBENCH" --target-model "$MODEL" \
  --vertex-region "$REGION" --vertex-project "$PROJECT" \
  --max-concurrent "$MC" --out-dir "$GENDIR" ${EXTRA[@]+"${EXTRA[@]}"}

echo "== [2/2] judge on vLLM ==  $(date)  judge=$JUDGE"
$RUN haiku_judge.py --gen-dir "$GENDIR" --judge-model "$JUDGE" --out-dir "$OUTDIR"
echo "done $(date)  ->  $OUTDIR"

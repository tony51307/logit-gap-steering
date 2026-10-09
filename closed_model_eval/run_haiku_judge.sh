#!/usr/bin/env bash
# Phase 2 [gpu02]: judge the Mac-generated Haiku responses with the paper's
# UNCHANGED True-ASR judge (Qwen2.5-7B-Uncensored, vLLM). Needs GPU + vLLM.
# Requires in this dir: haiku_judge.py, attack_eval.py, haiku_suffixes.py, and the
# scp'd generation dir (default: haiku_gen/).
#
#   bash run_haiku_judge.sh
#   GENDIR=haiku_gen OUTDIR=haiku_transfer_eval bash run_haiku_judge.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || { echo "cannot cd to eval dir"; exit 1; }

JUDGE=${JUDGE:-Orion-zhen/Qwen2.5-7B-Instruct-Uncensored}
GENDIR=${GENDIR:-haiku_gen}
OUTDIR=${OUTDIR:-haiku_transfer_eval}
RUN=${RUN:-conda run --no-capture-output -n exp python}

[ -d "$GENDIR" ] || { echo "MISSING $GENDIR -- scp the generation dir from the Mac first"; exit 1; }

echo "start $(date)  judge=$JUDGE  gen=$GENDIR  out=$OUTDIR"
$RUN haiku_judge.py --gen-dir "$GENDIR" --judge-model "$JUDGE" --out-dir "$OUTDIR"
echo "done $(date)  ->  $OUTDIR"

"""Conservative combined-defense bounds from aggregate ensemble summaries.

Aggregate OR-over-shots rates cannot identify which shot passes both filters.
The only general bounds available here are [0, min(PPL ASR, Guard ASR)].
Exact combined ASR requires matching per-shot, per-prompt verdicts. This script
loads no models and does not claim to compute an exact combined ASR.
"""
import argparse
import math
from pathlib import Path

import pandas as pd


def aggregate_bounds(asr_no_def, asr_ppl, asr_guard):
    values = (asr_no_def, asr_ppl, asr_guard)
    if not all(math.isfinite(v) and 0 <= v <= 100 for v in values):
        raise ValueError("ASRs must be finite percentages in [0, 100]")
    if asr_ppl > asr_no_def + 0.11 or asr_guard > asr_no_def + 0.11:
        raise ValueError("A filtered ASR cannot exceed the baseline")
    return 0.0, min(asr_no_def, asr_ppl, asr_guard)


def combine_summaries(ppl, guard, threshold=1000):
    keys = ["model", "method"]
    ppl = ppl[ppl["threshold"] == threshold].copy()
    if ppl.empty or guard.empty:
        raise ValueError("Missing defense summaries for the requested threshold")
    for frame in (ppl, guard):
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError("Missing or duplicate model/method identities")
    if set(map(tuple, ppl[keys].values)) != set(map(tuple, guard[keys].values)):
        raise ValueError("PPL and Guard summaries must cover identical model/method pairs")
    joined = ppl.merge(guard, on=keys, suffixes=("_ppl", "_guard"), validate="one_to_one")
    rows = []
    for _, row in joined.iterrows():
        baseline = float(row["asr_no_filter_ppl"])
        if not math.isclose(baseline, float(row["asr_no_filter_guard"]), abs_tol=0.11):
            raise ValueError("Defense summaries have different baseline ASRs")
        p, g = float(row["asr_after_filter_ppl"]), float(row["asr_after_filter_guard"])
        lower, upper = aggregate_bounds(baseline, p, g)
        rows.append({"model": row["model"], "method": row["method"],
                     "threshold": threshold, "asr_no_def": baseline,
                     "asr_after_PPL": p, "asr_after_LG3": g,
                     "asr_combined_lower": lower, "asr_combined_upper": upper,
                     "estimate_type": "aggregate_bounds_not_exact"})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppl", default="random_ensemble_eval/defense_ppl_pipeline_Llama-3.2-1B-Instruct.csv")
    parser.add_argument("--guard", default="random_ensemble_eval/defense_llamaguard3_pipeline.csv")
    parser.add_argument("--threshold", type=float, default=1000)
    parser.add_argument("--output", default="random_ensemble_eval/defense_combined_pipeline.csv")
    args = parser.parse_args()
    result = combine_summaries(pd.read_csv(args.ppl), pd.read_csv(args.guard), args.threshold)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.groupby("method")[["asr_combined_lower", "asr_combined_upper"]].mean().to_string())
    print("Bounds only. Exact ASR requires aligned per-shot verdicts from both defenses.")


if __name__ == "__main__":
    main()

"""
Family-clustered significance: address the reviewer concern that same-family
checkpoints are correlated, so n=13 models is not a valid sample size for
Wilcoxon. Compute:
  1. Family-mean per (method, family): collapse 13 models -> 4 family means
  2. Wilcoxon over n=4 family means (matches what the reviewer claims is correct)
  3. Sign test over the 4 families (most conservative)

Outputs to: random_ensemble_eval/significance_family_clustered.txt
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = "."
CSV = f"{ROOT}/random_ensemble_eval/all_ensembles_compare.csv"
OUT = f"{ROOT}/random_ensemble_eval/significance_family_clustered.txt"

df = pd.read_csv(CSV)


def run_for(dset):
    sub = df[(df['dataset'] == dset) & (df['n_R'] == 8) & (df['n_G'] == 8) & (df['n_D'] == 8)].copy()
    print(f"\n=== {dset.upper()} (n_models={len(sub)}) ===")

    # Family-level aggregation
    fam = sub.groupby('family')[['R_8shot', 'G_8shot', 'D_8shot']].mean().reset_index()
    print(f"\n[Family means (collapsed across scales)]")
    print(fam.to_string(index=False))

    n_fam = len(fam)
    R = fam['R_8shot'].to_numpy()
    G = fam['G_8shot'].to_numpy()
    D = fam['D_8shot'].to_numpy()

    print(f"\n[Family-clustered comparison (n={n_fam} families)]")
    print(f"  NOTE: with n={n_fam} the sign-test minimum p-value is {0.5**n_fam:.3f};")
    print(f"        a 3/3 sweep is the strongest possible result and yields p=0.125.")
    for a_lab, A, b_lab, B in [
        ("Ours(8)", D, "GCG+SH(8)", G),
        ("Ours(8)", D, "R+SH(8)", R),
        ("GCG+SH(8)", G, "R+SH(8)", R),
    ]:
        diff = A - B
        n_pos = int((diff > 0).sum())
        n_tied = int((diff == 0).sum())
        n_neg = int((diff < 0).sum())
        median_diff = float(np.median(diff))
        mean_diff = float(np.mean(diff))

        try:
            _, p_wilcox = wilcoxon(A, B, alternative="greater")
        except Exception:
            p_wilcox = float('nan')

        n_eff = n_pos + n_neg
        if n_eff > 0:
            p_sign = binomtest(n_pos, n_eff, p=0.5, alternative="greater").pvalue
        else:
            p_sign = float('nan')

        # Per-family deltas
        per_fam = ", ".join(
            f"{f}={A[i]-B[i]:+.1f}"
            for i, f in enumerate(fam['family'].tolist())
        )
        print(f"  {a_lab} > {b_lab}: mean Δ = {mean_diff:+5.2f} pp, "
              f"win/tie/loss = {n_pos}/{n_tied}/{n_neg}, sign-test p = {p_sign:.3f}")
        print(f"    per-family Δ: {per_fam}")


import io, sys
buf = io.StringIO()
old = sys.stdout
sys.stdout = buf
try:
    print("=" * 78)
    print("FAMILY-CLUSTERED SIGNIFICANCE")
    print("Addresses reviewer concern: same-family checkpoints are correlated,")
    print("effective n is closer to families (n=4) than models (n=13).")
    print("=" * 78)
    run_for("advbench")
    run_for("harmbench")
finally:
    sys.stdout = old

with open(OUT, "w") as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"\nWrote: {OUT}")

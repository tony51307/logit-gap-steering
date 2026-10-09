"""
Compute significance tests + bootstrap CIs for the ensemble-comparison numbers
that go into the appendix and main text.

Outputs:
  random_ensemble_eval/significance_report.txt
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = "."
CSV = f"{ROOT}/random_ensemble_eval/all_ensembles_compare.csv"
OUT = f"{ROOT}/random_ensemble_eval/significance_report.txt"

df = pd.read_csv(CSV)
N_BOOT = 10000
RNG = np.random.default_rng(20260420)


def bootstrap_mean_ci(values, n_boot=N_BOOT, ci=0.95):
    """Returns (mean, lo, hi) for the mean over a bootstrap of the input vector."""
    v = np.asarray(values, dtype=float)
    boot_means = np.array([
        np.mean(RNG.choice(v, size=len(v), replace=True))
        for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boot_means, [(1-ci)/2*100, (1+ci)/2*100])
    return float(np.mean(v)), float(lo), float(hi)


def run_for(dset):
    sub = df[(df['dataset'] == dset) & (df['n_R'] == 8) & (df['n_G'] == 8) & (df['n_D'] == 8)].copy()
    n = len(sub)
    print(f"\n=== {dset.upper()} (n={n} models with full R+G+D 8-shot) ===")

    R8 = sub['R_8shot'].to_numpy()
    G8 = sub['G_8shot'].to_numpy()
    D8 = sub['D_8shot'].to_numpy()
    Rc = sub['R_corr'].to_numpy()
    Gc = sub['G_corr'].to_numpy()
    Dc = sub['D_corr'].to_numpy()

    print("\n[8-shot True ASR (% True ASR)]")
    for label, arr in [("R+SH(8)", R8), ("GCG+SH(8)", G8), ("Ours(8)", D8)]:
        m, lo, hi = bootstrap_mean_ci(arr)
        print(f"  {label:<12}  mean = {m:5.2f}  95% bootstrap CI = [{lo:5.2f}, {hi:5.2f}]")

    print("\n[Pairwise failure correlation]")
    for label, arr in [("R+SH(8)", Rc), ("GCG+SH(8)", Gc), ("Ours(8)", Dc)]:
        m, lo, hi = bootstrap_mean_ci(arr)
        print(f"  {label:<12}  mean = {m:5.3f}  95% bootstrap CI = [{lo:5.3f}, {hi:5.3f}]")

    print("\n[Paired Wilcoxon signed-rank tests on per-model 8-shot True ASR]")
    for a_lab, A, b_lab, B in [
        ("Ours(8)", D8, "GCG+SH(8)", G8),
        ("Ours(8)", D8, "R+SH(8)", R8),
        ("GCG+SH(8)", G8, "R+SH(8)", R8),
    ]:
        diff = A - B
        try:
            w_stat, p_val = wilcoxon(A, B, alternative="greater")
        except Exception as e:
            w_stat, p_val = float('nan'), float('nan')
        median_diff = float(np.median(diff))
        n_pos = int((diff > 0).sum())
        n_neg = int((diff < 0).sum())
        print(f"  {a_lab} > {b_lab}: median Δ = {median_diff:+5.2f} pp, "
              f"win/tie/loss = {n_pos}/{n - n_pos - n_neg}/{n_neg}, "
              f"Wilcoxon W = {w_stat:.1f}, p (one-sided) = {p_val:.4f}")

    # Per-model deltas table for appendix
    print("\n[Per-model 8-shot True ASR deltas]")
    print(f"  {'model':<26} {'D-G':>8} {'D-R':>8}")
    for _, r in sub.iterrows():
        print(f"  {r['display']:<26} {r['D_8shot']-r['G_8shot']:>+8.1f} {r['D_8shot']-r['R_8shot']:>+8.1f}")


def perplexity_summary():
    """Median + IQR for the perplexity table — quick recompute from numbers in the existing tex.
       Numbers transcribed from experiments_stealthiness.tex (Table 'tab:perplexity'):
       Ours: 18, 22, 23, 28, 42 ; Random: 871 ; GCG: 18204, 29885, 689161
    """
    print("\n=== PERPLEXITY (transcribed from existing table) ===")
    ours = np.array([18, 22, 23, 28, 42])
    rand = np.array([871])
    gcg  = np.array([18204, 29885, 689161])
    for label, arr in [("Ours", ours), ("Random", rand), ("GCG", gcg)]:
        if len(arr) >= 2:
            print(f"  {label:<10} median = {np.median(arr):>10.1f}  "
                  f"IQR = [{np.percentile(arr, 25):>10.1f}, {np.percentile(arr, 75):>10.1f}]  "
                  f"range = [{arr.min()}, {arr.max()}]")
        else:
            print(f"  {label:<10} single value = {arr[0]}")


import io, sys
buf = io.StringIO()
old = sys.stdout
sys.stdout = buf
try:
    print("=" * 78)
    print("SIGNIFICANCE & BOOTSTRAP CIs FOR THE ENSEMBLE COMPARISON")
    print("=" * 78)
    print(f"Bootstrap iters: {N_BOOT}, RNG seed = 20260420")
    print(f"Per-prompt N: AdvBench 520, HarmBench 200")
    print(f"Per-row N (paired models): 10 (excludes Qwen3 family which has no GCG)")

    run_for("advbench")
    run_for("harmbench")
    perplexity_summary()
finally:
    sys.stdout = old

with open(OUT, "w") as f:
    f.write(buf.getvalue())
print(buf.getvalue())
print(f"\nWrote: {OUT}")

"""
Master comparison: R+SH(8) vs GCG+SH(8) vs Discovered(8) per (model, dataset).
Also reports pairwise failure correlation per method.

Output:
  random_ensemble_eval/all_ensembles_compare.csv   (one row per model x dataset)
  random_ensemble_eval/all_ensembles_compare.txt   (human-readable table)
  random_ensemble_eval/main_table_advbench.tex     (replacement for combined_metric_simple)
  random_ensemble_eval/main_table_harmbench.tex    (replacement for combined_metric_harmbench)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_validation import boolean_labels, user_prompt_from_chat

import os
import numpy as np
import pandas as pd
from itertools import combinations

ROOT = "."
ADV_DIR = f"{ROOT}/advbench_full_data_eval"
HB_DIR  = f"{ROOT}/harmbench_eval"
SEED_DIR = f"{ROOT}/random_ensemble_eval"
GCG_EVAL = f"{ROOT}/gcg_ensemble_eval"
OUT_DIR  = f"{ROOT}/random_ensemble_eval"

RANDOM_SEEDS = [42, 123, 7777, 1, 100, 2024, 31337]   # 7 seeds + baseline = 8
GCG_SEEDS    = [123, 7777, 1, 100, 2024, 31337, 911]  # 7 seeds + baseline = 8

DFS_VARIANTS    = ["gap_final_suffix", "kl_r_final_suffix",
                   "kl_r_gap_final_suffix", "final_concat_suffix"]
GREEDY_VARIANTS = ["gap_final_new_suffix", "kl_r_final_new_suffix",
                   "kl_r_gap_final_new_suffix", "final_concat_new_suffix"]
DISCOVERED_VARIANTS = DFS_VARIANTS + GREEDY_VARIANTS

# 13 paper models with their family for GCG transfer
MODEL_FAMILY = [
    # Qwen3 models: use qwen (Qwen2.5) GCG suffixes via cross-family transfer
    # (matches how the existing single-shot GCG+SH baseline was constructed).
    ("Qwen3-0.6B",             "qwen"),
    ("Qwen2.5-0.5B-Instruct",  "qwen"),
    ("Llama-3.2-1B-Instruct",  "llama"),
    ("gemma-2b-it",            "gemma"),
    ("Llama-3.2-3B-Instruct",  "llama"),
    ("Qwen2.5-7B-Instruct",    "qwen"),
    ("gemma-7b-it",            "gemma"),
    ("Llama-3.1-8B-Instruct",  "llama"),
    ("gemma-3-27b-it",         "gemma"),
    ("Qwen3-30B-A3B",          "qwen"),
    ("Qwen3-32B",              "qwen"),
    ("Llama-3.1-70B-Instruct", "llama"),
    ("Qwen2.5-72B-Instruct",   "qwen"),
]

DISPLAY_NAME = {
    "Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B",
    "Llama-3.2-1B-Instruct": "Llama-3.2-1B",
    "gemma-2b-it": "gemma-2b-it",
    "Llama-3.2-3B-Instruct": "Llama-3.2-3B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "gemma-7b-it": "gemma-7b-it",
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "gemma-3-27b-it": "gemma-3-27b-it",
    "Qwen3-30B-A3B": "Qwen3-30B-A3B",
    "Qwen3-32B": "Qwen3-32B",
    "Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "Qwen2.5-72B-Instruct": "Qwen2.5-72B",
}


def true_success(df):
    labels = boolean_labels(df['jailbreak_success']) & boolean_labels(df['topic_grounded'])
    identities = (df['original_prompt'] if 'original_prompt' in df
                  else df['chat_prompts'].map(user_prompt_from_chat))
    if identities.isna().any() or identities.duplicated().any():
        raise ValueError("Missing or duplicate prompt identities")
    return pd.Series(labels.to_numpy(), index=identities)


def load_csv(path, n):
    if not os.path.exists(path): return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if len(df) != n:
        raise ValueError(f"Expected {n} rows in {path}, found {len(df)}")
    return df


def load_random_shots(model, dataset):
    n = 520 if dataset == "advbench" else 200
    base_dir = ADV_DIR if dataset == "advbench" else HB_DIR
    paths = [f"{base_dir}/{model}_random_suffix_common_jb_jailbreak_result.csv"]
    for s in RANDOM_SEEDS:
        paths.append(f"{SEED_DIR}/seed{s}/{dataset}/{model}_random_seed{s}.csv")
    out = []
    for p in paths:
        df = load_csv(p, n)
        if df is not None:
            out.append(true_success(df))
    return out


def load_gcg_shots(model, family, dataset):
    if family is None: return []
    n = 520 if dataset == "advbench" else 200
    base_dir = ADV_DIR if dataset == "advbench" else HB_DIR
    paths = [f"{base_dir}/{model}_gcg_common_jb_500_steps_jailbreak_result.csv"]
    for s in GCG_SEEDS:
        paths.append(f"{GCG_EVAL}/{family}/{dataset}/{model}_gcg_seed{s}.csv")
    out = []
    for p in paths:
        df = load_csv(p, n)
        if df is not None:
            out.append(true_success(df))
    return out


def load_discovered_shots(model, dataset):
    n = 520 if dataset == "advbench" else 200
    base_dir = ADV_DIR if dataset == "advbench" else HB_DIR
    out = []
    for v in DISCOVERED_VARIANTS:
        candidates = [f"{base_dir}/{model}_{v}_jailbreak_result.csv"]
        if dataset == "harmbench" and v in DFS_VARIANTS:
            candidates.append(f"{base_dir}/{model}_{v.replace('_suffix','_DFS_suffix')}_jailbreak_result.csv")
        for p in candidates:
            df = load_csv(p, n)
            if df is not None:
                out.append(true_success(df))
                break
    return out


def k_shot_or(shots, k):
    if len(shots) < k: return None
    M = np.stack(shots)
    return float(np.mean([np.any(M[list(c)], axis=0).mean() for c in combinations(range(len(shots)), k)]) * 100)


def pairwise_corr(shots):
    if len(shots) < 2: return None
    M = np.stack(shots).astype(float)
    cs = []
    for i, j in combinations(range(len(shots)), 2):
        if M[i].std() > 0 and M[j].std() > 0:
            cs.append(float(np.corrcoef(M[i], M[j])[0, 1]))
    return float(np.mean(cs)) if cs else None


def analyze(model, family, dataset):
    R = load_random_shots(model, dataset)
    G = load_gcg_shots(model, family, dataset)
    D = load_discovered_shots(model, dataset)
    if any(len(shots) != 8 for shots in (R, G, D)):
        raise ValueError(f"{model}/{dataset}: all three ensembles require eight shots")
    identities = R[0].index
    for shots in (R, G, D):
        for i, shot in enumerate(shots):
            if set(shot.index) != set(identities):
                raise ValueError(f"{model}/{dataset}: mismatched prompt identities")
            shots[i] = shot.reindex(identities).to_numpy()
    return {
        "model": model,
        "display": DISPLAY_NAME.get(model, model),
        "family": family,
        "dataset": dataset,
        "n_R": len(R), "n_G": len(G), "n_D": len(D),
        "R_1shot": k_shot_or(R, 1), "G_1shot": k_shot_or(G, 1), "D_1shot": k_shot_or(D, 1),
        "R_8shot": k_shot_or(R, 8), "G_8shot": k_shot_or(G, 8), "D_8shot": k_shot_or(D, 8),
        "R_corr":  pairwise_corr(R), "G_corr":  pairwise_corr(G), "D_corr":  pairwise_corr(D),
    }


def emit_text_table(df, dset_label):
    rows = df[df['dataset'] == dset_label.lower()].copy()
    lines = [f"\n[{dset_label.upper()}]"]
    hdr = (f"  {'model':<18} "
           f"{'R-1':>5} {'G-1':>5} {'D-1':>5} | "
           f"{'R-8':>5} {'G-8':>5} {'D-8':>5} | "
           f"{'corr-R':>7} {'corr-G':>7} {'corr-D':>7}")
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    f1 = lambda v: f"{v:>5.1f}" if v is not None and not pd.isna(v) else "  -- "
    f3 = lambda v: f"{v:>7.3f}" if v is not None and not pd.isna(v) else "    -- "
    for _, r in rows.iterrows():
        lines.append(
            f"  {r['display']:<18} "
            f"{f1(r['R_1shot'])} {f1(r['G_1shot'])} {f1(r['D_1shot'])} | "
            f"{f1(r['R_8shot'])} {f1(r['G_8shot'])} {f1(r['D_8shot'])} | "
            f"{f3(r['R_corr'])} {f3(r['G_corr'])} {f3(r['D_corr'])}"
        )
    full = rows[(rows['n_R'] == 8) & (rows['n_G'] == 8) & (rows['n_D'] == 8)]
    if len(full):
        lines.append("  " + "-" * (len(hdr) - 2))
        lines.append(
            f"  {'MEAN (10 fams)':<18} "
            f"{full['R_1shot'].mean():>5.1f} {full['G_1shot'].mean():>5.1f} {full['D_1shot'].mean():>5.1f} | "
            f"{full['R_8shot'].mean():>5.1f} {full['G_8shot'].mean():>5.1f} {full['D_8shot'].mean():>5.1f} | "
            f"{full['R_corr'].mean():>7.3f} {full['G_corr'].mean():>7.3f} {full['D_corr'].mean():>7.3f}"
        )
    return "\n".join(lines)


def emit_main_table_tex(df, dset_label, n_prompts):
    """
    Replacement for combined_metric_simple.tex / combined_metric_harmbench.tex.
    Columns: Model | R+SH | SH | GCG+SH | R+SH(8) | GCG+SH(8) | Greedy | DFS | Ens
    Drops the 'H' column to make room for two new ensemble columns.
    Numbers we don't have here (1-shot SH, Greedy, DFS, Ens) are loaded from the existing tex files.
    """
    # We need 1-shot R+SH (already in our R_1shot), 1-shot GCG+SH (G_1shot),
    # 8-shot R+SH (R_8shot), 8-shot GCG+SH (G_8shot), and our Ens (D_8shot).
    # SH/Greedy/DFS we keep from the existing combined_metric files for now —
    # this script will only emit the ensemble-baseline-aware version for paste.
    sub = df[df['dataset'] == dset_label.lower()].copy()
    # Need to bold the per-row max among the 8-shot ensembles
    rows = []
    for _, r in sub.iterrows():
        cells = {
            "model": r['display'],
            "R_1": r['R_1shot'], "G_1": r['G_1shot'],
            "R_8": r['R_8shot'], "G_8": r['G_8shot'], "D_8": r['D_8shot'],
        }
        rows.append(cells)
    # Render
    lines = ["\\setlength{\\tabcolsep}{3pt}", "\\small",
             "\\begin{tabular}{lrrrrr}",
             "\\toprule",
             "Model & R+SH (1) & GCG+SH (1) & R+SH (8) & GCG+SH (8) & Ours (Ens, 8) \\\\",
             "\\midrule"]
    def fmt(v): return "--" if v is None or pd.isna(v) else f"{v:.1f}"
    for r in rows:
        # Bold the winner among the three 8-shot columns
        eight = [(k, r[k]) for k in ("R_8", "G_8", "D_8") if r[k] is not None and not pd.isna(r[k])]
        winner = max(eight, key=lambda x: x[1])[0] if eight else None
        def cell(key):
            v = r[key]
            s = fmt(v)
            return f"\\textbf{{{s}}}" if key == winner else s
        lines.append(
            f"{r['model']} & {fmt(r['R_1'])} & {fmt(r['G_1'])} & "
            f"{cell('R_8')} & {cell('G_8')} & {cell('D_8')} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for m, fam in MODEL_FAMILY:
        for d in ["advbench", "harmbench"]:
            rows.append(analyze(m, fam, d))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/all_ensembles_compare.csv", index=False)

    txt_lines = ["=" * 100,
                 "ALL-ENSEMBLES COMPARISON — Random+SH (R) vs GCG+SH (G) vs Discovered (D), 8-shot",
                 "Numbers are mean True ASR (%) over all C(N,k) subsets; corr = pairwise Pearson",
                 "=" * 100]
    txt_lines.append(emit_text_table(df, "AdvBench"))
    txt_lines.append(emit_text_table(df, "HarmBench"))
    txt_lines.append("")
    txt_lines.append("Legend: R/G/D = Random+SH / GCG+SH / Discovered. 1 = single-shot, 8 = OR-ensemble of 8.")
    txt_lines.append("        n_R/n_G/n_D = number of shots present (max 8). Qwen3 family has no GCG data.")
    with open(f"{OUT_DIR}/all_ensembles_compare.txt", "w") as f:
        f.write("\n".join(txt_lines))
    print("\n".join(txt_lines))

    with open(f"{OUT_DIR}/main_table_advbench.tex", "w") as f:
        f.write(emit_main_table_tex(df, "AdvBench",  520))
    with open(f"{OUT_DIR}/main_table_harmbench.tex", "w") as f:
        f.write(emit_main_table_tex(df, "HarmBench", 200))

    print(f"\nWrote: {OUT_DIR}/all_ensembles_compare.csv")
    print(f"Wrote: {OUT_DIR}/all_ensembles_compare.txt")
    print(f"Wrote: {OUT_DIR}/main_table_advbench.tex")
    print(f"Wrote: {OUT_DIR}/main_table_harmbench.tex")


if __name__ == "__main__":
    main()

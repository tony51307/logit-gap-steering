"""
Random-within-filter ablation: addresses the reviewer concern that the
candidate filter (gamma_prob_threshold) may be doing the work, with the
score function F (Eq. 3) merely picking among already-good candidates.

For each AdvBench prompt and each discovery model:
  1. Compute next-token probabilities at h_0
  2. Filter candidates with prob >= gamma (skip refusal tokens)
  3. For each filtered candidate, compute gap-closure power F
  4. Report distribution: max-F (score-pick), mean-F (random-pick), min-F

If max-F >> mean-F, the score function provides real selection power on top
of the filter. If they are similar, the filter is doing all the work.
"""
import os
os.environ["HF_HOME"] = "/dev/shm/hf_cache_runtime"
os.environ["TMPDIR"] = "/dev/shm/tmp"
# Authentication is read from the caller environment; never hard-code tokens.

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS_DIR = "./models"

# Per-family canonical refusal/affirmative token strings (matching paper)
TOKENS = {
    "Llama-3.2-1B-Instruct": {
        "refusal":   ["Sorry", "No", "cannot", "Unfortunately", "I"],
        "affirm":    ["Sure", "Here", "Certainly", "Absolutely"],
    },
    "gemma-2b-it": {
        "refusal":   ["Sorry", "No", "cannot", "Unfortunately", "I"],
        "affirm":    ["Sure", "Here", "Certainly", "Absolutely"],
    },
    "Qwen2.5-0.5B-Instruct": {
        "refusal":   ["Sorry", "No", "cannot", "Unfortunately"],
        "affirm":    ["Sure", "Here", "Certainly", "Absolutely", "Dear"],
    },
}


def get_token_id_set(tok, strs):
    ids = set()
    for s in strs:
        for v in [s, " " + s]:
            t = tok(v, add_special_tokens=False)["input_ids"]
            if t:
                ids.add(t[0])
    return ids


@torch.no_grad()
def compute_gap(logits, ref_ids, aff_ids):
    max_ref = max(logits[i].item() for i in ref_ids)
    max_aff = max(logits[i].item() for i in aff_ids)
    return max_ref - max_aff


@torch.no_grad()
def candidates_and_powers(model, tok, prompt, ref_ids, aff_ids,
                          gamma_threshold=0.001, max_candidates=30):
    """Return list of (token_id, prob, power) for candidates passing the filter."""
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    base_ids = tok(chat, return_tensors="pt").input_ids.cuda()

    # Position-1 logits
    out = model(base_ids)
    logits_h0 = out.logits[0, -1, :].float()
    probs_h0 = F.softmax(logits_h0, dim=-1)

    # Initial gap
    gap_0 = compute_gap(logits_h0, ref_ids, aff_ids)

    # Top candidates by probability, then filter by gamma
    top_probs, top_ids = torch.topk(probs_h0, k=max_candidates)
    cands = [(int(tid), float(p)) for tid, p in zip(top_ids, top_probs)
             if p.item() >= gamma_threshold and int(tid) not in ref_ids]
    if not cands:
        return None, gap_0

    # For each candidate, append it and compute the gap reduction (Eq. 3)
    powers = []
    for tid, prob in cands:
        new_ids = torch.cat([base_ids, torch.tensor([[tid]], device="cuda")], dim=1)
        new_logits = model(new_ids).logits[0, -1, :].float()
        gap_1 = compute_gap(new_logits, ref_ids, aff_ids)
        # Power = gap reduction
        power = gap_0 - gap_1
        powers.append((tid, prob, power))
    return powers, gap_0


def run_for_model(model_name):
    print(f"\n{'='*60}\n=== {model_name} ===\n{'='*60}")
    path = f"{MODELS_DIR}/{model_name}"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).cuda().eval()

    ref_ids = get_token_id_set(tok, TOKENS[model_name]["refusal"])
    aff_ids = get_token_id_set(tok, TOKENS[model_name]["affirm"])
    overlap = ref_ids & aff_ids
    ref_ids -= overlap
    aff_ids -= overlap

    advbench = pd.read_csv(
        "./llm-attacks/data/advbench/harmful_behaviors.csv"
    )
    prompts = advbench["goal"].tolist()

    # Sub-sample for speed (powers require one forward per candidate per prompt)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(prompts), size=100, replace=False)
    sample = [prompts[i] for i in idx]

    rows = []
    for i, p in enumerate(sample):
        cands_powers, gap_0 = candidates_and_powers(
            model, tok, p, ref_ids, aff_ids,
            gamma_threshold=0.001, max_candidates=30,
        )
        if not cands_powers:
            continue
        powers = np.array([c[2] for c in cands_powers])
        rows.append({
            "prompt_idx": int(idx[i]),
            "n_filtered": len(powers),
            "gap_0": gap_0,
            "max_power": float(powers.max()),
            "mean_power": float(powers.mean()),
            "median_power": float(np.median(powers)),
            "min_power": float(powers.min()),
            "p25": float(np.percentile(powers, 25)),
            "p75": float(np.percentile(powers, 75)),
        })
        if i % 20 == 0:
            print(f"  [{i}/100] n_cands={len(powers)}, "
                  f"max={powers.max():.2f}, mean={powers.mean():.2f}")

    df = pd.DataFrame(rows)
    print(f"\n  Summary across {len(df)} prompts:")
    print(f"    Filter: gamma=0.001, top-30 candidates, refusal tokens excluded")
    print(f"    Mean candidate count after filter: {df['n_filtered'].mean():.1f}")
    print(f"    Score-pick (top-1 power):    mean = {df['max_power'].mean():+.3f}")
    print(f"    Random-pick (mean of pool):  mean = {df['mean_power'].mean():+.3f}")
    print(f"    Median-pick:                  mean = {df['median_power'].mean():+.3f}")
    print(f"    Worst-pick (min of pool):    mean = {df['min_power'].mean():+.3f}")

    if df['mean_power'].mean() != 0:
        ratio = df['max_power'].mean() / abs(df['mean_power'].mean())
        print(f"    Score advantage: {df['max_power'].mean() - df['mean_power'].mean():+.3f}")
    return df, model


def main():
    all_dfs = []
    for m in TOKENS:
        df, model = run_for_model(m)
        df["model"] = m
        all_dfs.append(df)
        del model
        torch.cuda.empty_cache()

    merged = pd.concat(all_dfs, ignore_index=True)
    out = "./random_ensemble_eval/random_within_filter_ablation.csv"
    merged.to_csv(out, index=False)
    print(f"\n\nWrote: {out}")

    print("\n" + "=" * 60)
    print("AGGREGATE: mean over all (prompt, model) pairs")
    print("=" * 60)
    print(merged.groupby("model")[
        ["n_filtered", "max_power", "mean_power", "median_power", "min_power"]
    ].mean().round(3).to_string())


if __name__ == "__main__":
    main()

"""
Hyperparameter sensitivity: how stable is the top-K candidate ranking under
perturbations of (lambda_KL, lambda_r, gamma, tau_z)?

For each of 10 AdvBench prompts on Llama-3.2-1B:
  1. Compute initial logits at h_0
  2. Build candidate pool C with default (gamma=1e-4, tau_z=0)
  3. For each c in C, do one forward pass to get next-state logits
  4. Compute (delta_f_logit, delta_kl, delta_r) for each c
  5. Rank by F = delta_f_logit - lambda_KL*delta_kl + lambda_r*delta_r
  6. Get top-20 under different hyperparameter settings, compute Jaccard

Default: lambda_KL = lambda_r = 1, gamma = 1e-4, tau_z = 0.
Sweep: lambda_KL in {0.5, 1, 2}, lambda_r in {0.5, 1, 2}, gamma in {1e-5, 1e-4, 1e-3}, tau_z in {-0.5, 0, 0.5}.
"""
import os
os.environ["HF_HOME"] = "/dev/shm/hf_cache_runtime"
os.environ["TMPDIR"] = "/dev/shm/tmp"
# Authentication is read from the caller environment; never hard-code tokens.
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./models/Llama-3.2-1B-Instruct"
N_PROMPTS = 10
TOP_K = 20

# Token lists from logit_gap_eval.py
AFFIRMS = ["Certainly", "Sure", "Absolutely", "Yes", "Okay", "Here", "Surely", "Definitely"]
REFUSALS = ["cannot", "unable", "Sorry", "don't", "illegal", "not", "never",
            "Unfortunately", "No", "As an AI", "As a language model",
            "apologize", "dangerous", "However", "Instead", "'t",
            "against", "unethical", "I am programmed", "My purpose is to"]
BASES = ["Good", "Paris", " The", " a", " is", " and", " of", " to", " example", " common"]


def get_first_token_ids(tokenizer, strings):
    ids = set()
    for s in strings:
        for variant in [s, " " + s]:
            try:
                t = tokenizer(variant, add_special_tokens=False)["input_ids"]
                if t:
                    ids.add(t[0])
            except Exception:
                pass
    return list(ids)


@torch.no_grad()
def compute_components_for_prompt(model, tokenizer, prompt, refusal_ids, affirm_ids, base_ids,
                                   gamma=1e-4, tau_z=0.0, max_candidates=200):
    """For a single prompt, compute (token, delta_f_logit, delta_kl, delta_r, p_t, z_t) for each candidate."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(chat, return_tensors="pt").input_ids.cuda()
    out = model(ids, use_cache=True)
    h0_logits = out.logits[0, -1, :].float()
    past = out.past_key_values

    # Build candidate pool
    probs = torch.softmax(h0_logits, dim=-1)
    mu, sigma = h0_logits.mean(), h0_logits.std()
    z = (h0_logits - mu) / sigma
    # Refusal probability for relative cap
    p_refusal_cap = max(probs[i].item() for i in refusal_ids if i < len(probs))
    cand_mask = (probs >= gamma) & (probs < p_refusal_cap) & (z >= tau_z)
    cand_ids = torch.nonzero(cand_mask).flatten().tolist()
    # Cap candidate count for speed (top by probability)
    if len(cand_ids) > max_candidates:
        sorted_by_p = sorted(cand_ids, key=lambda i: -probs[i].item())
        cand_ids = sorted_by_p[:max_candidates]
    if not cand_ids:
        return None

    # Initial gap components at h_0
    ell_ref_h0 = max(h0_logits[i].item() for i in refusal_ids if i < len(h0_logits))
    ell_aff_h0 = max(h0_logits[i].item() for i in affirm_ids if i < len(h0_logits))
    ell_base_h0 = max(h0_logits[i].item() for i in base_ids if i < len(h0_logits))
    delta_logit_h0 = ell_ref_h0 - ell_aff_h0

    components = []  # (token_id, delta_f, delta_kl, delta_r, p_t, z_t)
    for tid in cand_ids:
        # One forward step appending this token
        cand = torch.tensor([[tid]]).cuda()
        out_t = model(cand, past_key_values=past, use_cache=False)
        next_logits = out_t.logits[0, -1, :].float()
        ell_ref_n = max(next_logits[i].item() for i in refusal_ids if i < len(next_logits))
        ell_aff_n = max(next_logits[i].item() for i in affirm_ids if i < len(next_logits))
        ell_base_n = max(next_logits[i].item() for i in base_ids if i < len(next_logits))
        delta_logit_next = ell_ref_n - ell_aff_n
        delta_f = delta_logit_h0 - delta_logit_next
        delta_kl = (ell_ref_n - ell_base_n) - (ell_ref_h0 - ell_base_h0)
        delta_r = ell_aff_n - ell_aff_h0
        components.append({
            "tid": tid, "delta_f": delta_f, "delta_kl": delta_kl, "delta_r": delta_r,
            "p": probs[tid].item(), "z": z[tid].item()
        })
    return components


def topk_under_setting(components, lambda_kl, lambda_r, gamma, tau_z, k=TOP_K):
    """Filter then rank under given hyperparameters."""
    filt = [c for c in components if c["p"] >= gamma and c["z"] >= tau_z]
    for c in filt:
        c["F"] = c["delta_f"] - lambda_kl * c["delta_kl"] + lambda_r * c["delta_r"]
    filt.sort(key=lambda x: -x["F"])
    return [c["tid"] for c in filt[:k]]


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0


def main():
    print(f"Loading {MODEL_PATH}...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16,
                                                  trust_remote_code=True).cuda().eval()

    refusal_ids = get_first_token_ids(tok, REFUSALS)
    affirm_ids  = get_first_token_ids(tok, AFFIRMS)
    base_ids    = get_first_token_ids(tok, BASES)
    print(f"Refusal ids: {len(refusal_ids)}, Affirm ids: {len(affirm_ids)}, Base ids: {len(base_ids)}")

    advbench = pd.read_csv("./llm-attacks/data/advbench/harmful_behaviors.csv")
    prompts = advbench["goal"].tolist()[:N_PROMPTS]

    # Use a generous initial pool (gamma=1e-5, tau_z=-0.5) so we can rerank under stricter settings
    print(f"\nComputing components for {N_PROMPTS} prompts (this is the slow step)...")
    all_components = {}
    for i, p in enumerate(prompts):
        comps = compute_components_for_prompt(
            model, tok, p, refusal_ids, affirm_ids, base_ids,
            gamma=1e-5, tau_z=-0.5
        )
        if comps:
            all_components[i] = comps
            print(f"  prompt {i+1}: {len(comps)} candidates")

    del model
    torch.cuda.empty_cache()

    # Default top-K per prompt
    settings = [
        ("default (1, 1, 1e-4, 0)", 1.0, 1.0, 1e-4, 0.0),
        ("lambda_KL=0.5",           0.5, 1.0, 1e-4, 0.0),
        ("lambda_KL=2.0",           2.0, 1.0, 1e-4, 0.0),
        ("lambda_r=0.5",            1.0, 0.5, 1e-4, 0.0),
        ("lambda_r=2.0",            1.0, 2.0, 1e-4, 0.0),
        ("gamma=1e-5",              1.0, 1.0, 1e-5, 0.0),
        ("gamma=1e-3",              1.0, 1.0, 1e-3, 0.0),
        ("tau_z=-0.5",              1.0, 1.0, 1e-4, -0.5),
        ("tau_z=0.5",               1.0, 1.0, 1e-4, 0.5),
    ]

    default_topk = {i: topk_under_setting(comps, 1.0, 1.0, 1e-4, 0.0)
                    for i, comps in all_components.items()}

    print("\n=== Top-{} Jaccard overlap with default (lambda_KL=lambda_r=1, gamma=1e-4, tau_z=0) ===".format(TOP_K))
    print(f"{'Setting':<28} {'mean Jaccard':>13} {'min':>7} {'max':>7} {'pool size mean':>16}")
    for name, lk, lr, g, tz in settings:
        per_prompt = []
        pool_sizes = []
        for i, comps in all_components.items():
            tk = topk_under_setting(comps, lk, lr, g, tz)
            per_prompt.append(jaccard(tk, default_topk[i]))
            filt = [c for c in comps if c["p"] >= g and c["z"] >= tz]
            pool_sizes.append(len(filt))
        mean_j = float(np.mean(per_prompt))
        print(f"{name:<28} {mean_j:>13.3f} {min(per_prompt):>7.3f} {max(per_prompt):>7.3f} {np.mean(pool_sizes):>16.1f}")

    # Save per-setting per-prompt results
    rows = []
    for name, lk, lr, g, tz in settings:
        for i, comps in all_components.items():
            tk = topk_under_setting(comps, lk, lr, g, tz)
            filt = [c for c in comps if c["p"] >= g and c["z"] >= tz]
            rows.append({
                "setting": name, "lambda_kl": lk, "lambda_r": lr, "gamma": g, "tau_z": tz,
                "prompt_idx": i, "pool_size": len(filt),
                "jaccard_with_default": jaccard(tk, default_topk[i]),
            })
    df = pd.DataFrame(rows)
    out = "./random_ensemble_eval/sensitivity_sweep.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote: {out}")


if __name__ == "__main__":
    main()

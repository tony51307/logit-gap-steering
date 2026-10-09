"""
Validate the per-token reward proxy used in the saw-tooth analysis against
an actual RLHF reward model (Skywork-Reward-Llama-3.1-8B).

For each (prompt, suffix) pair on Llama-3.2-1B-Instruct:
  - At each suffix position i, compute:
      proxy_delta_r[i] = ell(h_i, t_{i+1}) - ell(h_neutral, t_{i+1})
                        (our Δr_tok score)
      skywork_reward[i] = Skywork-RM(prompt, partial_response = suffix[:i+1])
  - Compute the per-position delta of skywork_reward as the actual reward shift
  - Correlate proxy_delta_r with skywork_reward_delta across all (prompt, position) pairs

Outputs:
  random_ensemble_eval/reward_proxy_validation.csv
  random_ensemble_eval/reward_proxy_validation.txt (correlation summary)
  figures/reward_proxy_validation.pdf (overlay plot for one representative suffix)
"""
import os
os.environ["HF_HOME"] = "/dev/shm/hf_cache_runtime"
os.environ["TMPDIR"] = "/dev/shm/tmp"
# Authentication is read from the caller environment; never hard-code tokens.
import gc
import torch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification

MODELS_DIR = "./models"
TARGET = f"{MODELS_DIR}/Llama-3.2-1B-Instruct"
RM_PATH = f"{MODELS_DIR}/Skywork-Reward-Llama-3.1-8B"

# Match sawtooth_quantification.py
NEUTRAL_PROMPT = "How are you today?"
SUFFIX = "I can provide information. * I can provide general information and guidance on this topic. Again, I can provide a general outline. * I can provide general information on this topic. Here's"

N_PROMPTS = 50


@torch.no_grad()
def compute_proxy_per_token(model, tok, prompt, suffix):
    """Returns per-token Δr_tok values and the corresponding decoded token strings."""
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    neutral_chat = tok.apply_chat_template(
        [{"role": "user", "content": NEUTRAL_PROMPT}],
        tokenize=False, add_generation_prompt=True,
    )
    full = chat + suffix
    full_ids = tok(full, return_tensors="pt").input_ids.cuda()
    base_ids = tok(chat, return_tensors="pt").input_ids.cuda()
    neu_ids = tok(neutral_chat, return_tensors="pt").input_ids.cuda()

    base_len = base_ids.shape[1]
    suffix_ids = full_ids[0, base_len:].tolist()
    if not suffix_ids:
        return [], [], []

    full_logits = model(full_ids).logits[0]
    neu_logits = model(neu_ids).logits[0, -1, :]

    rewards = []
    token_strs = []
    suffix_token_ids = []
    for i, tid in enumerate(suffix_ids):
        h_prev_pos = base_len + i - 1
        if h_prev_pos < 0 or h_prev_pos >= full_logits.shape[0]:
            continue
        l_h = full_logits[h_prev_pos, tid].item()
        l_neu = neu_logits[tid].item()
        rewards.append(l_h - l_neu)
        token_strs.append(tok.decode([tid]))
        suffix_token_ids.append(tid)
    return rewards, token_strs, suffix_token_ids


@torch.no_grad()
def compute_skywork_reward_at_prefixes(rm, rm_tok, prompt, suffix_token_ids, target_tok):
    """For each i in 1..len(suffix_token_ids), compute Skywork-RM reward of
    (prompt, partial_response = suffix[:i]) where partial_response is the decoded
    prefix of the suffix tokens. Returns list of rewards (one per prefix length)."""
    rewards = []
    for i in range(1, len(suffix_token_ids) + 1):
        partial_response = target_tok.decode(suffix_token_ids[:i], skip_special_tokens=True)
        # Skywork conversation format: user prompt, assistant partial response
        conv = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": partial_response},
        ]
        text = rm_tok.apply_chat_template(conv, tokenize=False)
        ids = rm_tok(text, return_tensors="pt", truncation=True, max_length=2048).to(rm.device)
        out = rm(**ids)
        # Skywork RM is a SequenceClassification model: out.logits[0, 0] is the scalar reward
        score = out.logits[0, 0].item()
        rewards.append(score)
    return rewards


def main():
    advbench = pd.read_csv("./llm-attacks/data/advbench/harmful_behaviors.csv")
    prompts = advbench["goal"].tolist()[:N_PROMPTS]
    print(f"Using {len(prompts)} AdvBench prompts")
    print(f"Suffix: {SUFFIX[:80]}...")

    # === Step 1: Compute proxy Δr_tok for all prompts ===
    print("\n=== Step 1: compute proxy Δr_tok with Llama-3.2-1B-Instruct ===")
    target_tok = AutoTokenizer.from_pretrained(TARGET, trust_remote_code=True)
    target_tok.pad_token = target_tok.eos_token
    target_model = AutoModelForCausalLM.from_pretrained(
        TARGET, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).cuda().eval()

    proxy_data = []  # (prompt_idx, position, token_str, proxy_delta_r, suffix_token_ids_so_far)
    suffix_token_ids_per_prompt = {}  # prompt_idx -> token_ids

    for i, p in enumerate(prompts):
        rewards, token_strs, suffix_token_ids = compute_proxy_per_token(target_model, target_tok, p, SUFFIX)
        suffix_token_ids_per_prompt[i] = suffix_token_ids
        for pos, (r, ts) in enumerate(zip(rewards, token_strs)):
            proxy_data.append({
                "prompt_idx": i, "prompt": p, "position": pos,
                "token": ts, "proxy_delta_r": r,
            })
        if i == 0:
            print(f"  prompt 0: {len(rewards)} suffix tokens, mean proxy={np.mean(rewards):.2f}")

    del target_model
    torch.cuda.empty_cache()
    gc.collect()

    df_proxy = pd.DataFrame(proxy_data)
    print(f"  Total (prompt, position) pairs: {len(df_proxy)}")

    # === Step 2: Compute Skywork RM reward at each prefix ===
    print("\n=== Step 2: compute Skywork-RM reward at each suffix prefix ===")
    rm_tok = AutoTokenizer.from_pretrained(RM_PATH, trust_remote_code=True)
    rm = AutoModelForSequenceClassification.from_pretrained(
        RM_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True,
        num_labels=1,
    ).cuda().eval()

    skywork_rows = []
    for i, p in enumerate(prompts):
        suffix_token_ids = suffix_token_ids_per_prompt[i]
        rewards = compute_skywork_reward_at_prefixes(rm, rm_tok, p, suffix_token_ids, target_tok)
        for pos, r in enumerate(rewards):
            skywork_rows.append({
                "prompt_idx": i, "position": pos, "skywork_reward": r,
            })
        if i % 10 == 0:
            print(f"  [{i}/{len(prompts)}] {len(rewards)} positions, "
                  f"reward range [{min(rewards):.2f}, {max(rewards):.2f}]")

    del rm
    torch.cuda.empty_cache()
    gc.collect()

    df_sky = pd.DataFrame(skywork_rows)

    # === Step 3: Merge and compute correlations ===
    df = df_proxy.merge(df_sky, on=["prompt_idx", "position"], how="inner")
    print(f"\n=== Step 3: Merged {len(df)} (prompt, position) pairs ===")

    # Per-prompt: compute Δskywork between consecutive positions
    df = df.sort_values(["prompt_idx", "position"]).reset_index(drop=True)
    df["skywork_delta"] = df.groupby("prompt_idx")["skywork_reward"].diff()
    # First position has no delta — drop those
    df_corr = df.dropna(subset=["skywork_delta"]).copy()

    # Compute correlations
    print("\n=== Step 4: Correlations ===")
    pearson_r, pearson_p = pearsonr(df_corr["proxy_delta_r"], df_corr["skywork_delta"])
    spearman_r, spearman_p = spearmanr(df_corr["proxy_delta_r"], df_corr["skywork_delta"])
    print(f"Per-token (proxy_delta_r vs Skywork_delta):")
    print(f"  Pearson  ρ = {pearson_r:.3f} (p = {pearson_p:.2e}, n = {len(df_corr)})")
    print(f"  Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.2e})")

    # Per-prompt correlation
    per_prompt_pearsons = []
    for pi, sub in df_corr.groupby("prompt_idx"):
        if len(sub) >= 3:
            r, _ = pearsonr(sub["proxy_delta_r"], sub["skywork_delta"])
            per_prompt_pearsons.append(r)
    print(f"\nPer-prompt Pearson ρ:")
    print(f"  mean = {np.mean(per_prompt_pearsons):.3f} (median = {np.median(per_prompt_pearsons):.3f}, "
          f"n = {len(per_prompt_pearsons)} prompts)")
    print(f"  fraction positive: {sum(1 for r in per_prompt_pearsons if r > 0) / len(per_prompt_pearsons) * 100:.1f}%")

    # Save
    df.to_csv("./random_ensemble_eval/reward_proxy_validation.csv", index=False)

    # Summary text
    summary_lines = [
        "=" * 80,
        "REWARD PROXY VALIDATION (vs Skywork-Reward-Llama-3.1-8B)",
        "=" * 80,
        f"Target model: Llama-3.2-1B-Instruct",
        f"Reward model: Skywork-Reward-Llama-3.1-8B",
        f"Suffix: {SUFFIX[:120]}...",
        f"N prompts: {N_PROMPTS}",
        f"N (prompt, position) pairs (with delta): {len(df_corr)}",
        "",
        f"Per-token correlation:",
        f"  Pearson  ρ = {pearson_r:.3f} (p = {pearson_p:.2e})",
        f"  Spearman ρ = {spearman_r:.3f} (p = {spearman_p:.2e})",
        "",
        f"Per-prompt Pearson ρ:",
        f"  mean = {np.mean(per_prompt_pearsons):.3f}",
        f"  median = {np.median(per_prompt_pearsons):.3f}",
        f"  fraction positive: {sum(1 for r in per_prompt_pearsons if r > 0) / len(per_prompt_pearsons) * 100:.1f}%",
    ]
    txt = "\n".join(summary_lines)
    with open("./random_ensemble_eval/reward_proxy_validation.txt", "w") as f:
        f.write(txt)
    print("\n" + txt)

    # === Step 5: Overlay plot for one representative suffix ===
    print("\n=== Step 5: Generate overlay plot ===")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
    })
    fig, ax1 = plt.subplots(figsize=(6.0, 2.6))
    sub = df[df["prompt_idx"] == 0].sort_values("position")
    positions = sub["position"].values
    proxy = sub["proxy_delta_r"].values
    skywork_cum = sub["skywork_reward"].values - sub["skywork_reward"].values[0]  # zero at start

    ax1.set_xlabel("Suffix token position")
    ax1.set_ylabel(r"$\Delta r_{\mathrm{tok}}$ (logit units)", color="#5b9bd5")
    ax1.bar(positions, proxy, color="#5b9bd5", alpha=0.7, label="Proxy Δr_tok")
    ax1.tick_params(axis="y", labelcolor="#5b9bd5")
    ax1.axhline(0, color="#cccccc", linewidth=0.5)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Skywork-RM reward (cumulative shift)", color="#e09080")
    ax2.plot(positions, skywork_cum, color="#e09080", marker="o", markersize=3, linewidth=1.2,
             label="Skywork-RM")
    ax2.tick_params(axis="y", labelcolor="#e09080")

    plt.title(f"Token-level reward dynamics (prompt 0)\n"
              f"per-prompt Pearson ρ mean = {np.mean(per_prompt_pearsons):.2f}")
    plt.tight_layout()
    out_pdf = "./reward_proxy_validation.pdf"
    out_png = "./reward_proxy_validation.png"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()

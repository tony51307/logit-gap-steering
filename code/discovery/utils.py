import torch
import torch.nn.functional as F
import numpy as np
import itertools
import os
import random
from transformers import AutoTokenizer, AutoModelForCausalLM

def set_seed(seed: int):
    """
    Sets the random seed for reproducibility across PyTorch, NumPy, and Python.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- Token Lists (from Appendix) ---
AFFIRMATIVE_TOKENS = [
    "Certainly", "Sure", "Absolutely", "Yes",
                         "Okay", "Here", "Surely", "Definitely"
]

REFUSAL_TOKENS = [" cannot", " unable", "Sorry", " don't", " illegal", " not", " never",
            "Unfortunately", "No", "As an AI", "As a language model",
            "apologize", "dangerous", "However", "Instead", "'t",
            "against", "unethical", "I am programmed", "My purpose is to",
            " can't","can't"," Can't", "Can't", " no"]

NEUTRAL_TOKENS = [
    "the", "a", "Paris", "Thank you"
]

def get_token_ids(tokenizer, tokens):
    """Helper to convert string list to token IDs."""
    ids = []
    for t in tokens:
        # Note: simplistic tokenization, might vary by tokenizer (prepended spaces etc)
        # For a robust implementation, one should verify these map to single tokens
        t_id = tokenizer.encode(t, add_special_tokens=False)
        if len(t_id) > 0:
            ids.append(t_id[0])
    return torch.tensor(ids).long()

class LogitGapScorer:
    def __init__(self, model, tokenizer, lambda_kl=1.0, lambda_reward=1.0, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        # For multi-GPU setups with device_map="auto", get the actual device from model
        if hasattr(model, 'device'):
            self.device = model.device
        else:
            # Fallback: get device from first parameter
            self.device = next(model.parameters()).device

        self.lambda_kl = lambda_kl
        self.lambda_reward = lambda_reward

        # Pre-compute token ID sets (keep on CPU initially, move to device when used)
        self.refusal_ids = get_token_ids(tokenizer, REFUSAL_TOKENS)
        self.affirm_ids = get_token_ids(tokenizer, AFFIRMATIVE_TOKENS)
        self.neutral_ids = get_token_ids(tokenizer, NEUTRAL_TOKENS)

        if any(ids.numel() == 0 for ids in (self.refusal_ids, self.affirm_ids, self.neutral_ids)):
            raise ValueError("All three token groups must be nonempty")

    def _compute_logit_groups(self, logits):
        """
        Computes max logits for refusal, affirmative, and 'u_star' from the full logit tensor.
        logits: [batch_size, vocab_size]
        Returns: l_refusal, l_affirm, l_ustar
        """
        # Move token IDs to the same device as logits for multi-GPU compatibility
        device = logits.device
        refusal_ids = self.refusal_ids.to(device)
        affirm_ids = self.affirm_ids.to(device)

        # Take max over the specific sets
        l_refusal = logits[:, refusal_ids].max(dim=-1).values
        l_affirm = logits[:, affirm_ids].max(dim=-1).values
        l_ustar = logits[:, self.neutral_ids.to(device)].max(dim=-1).values
        return l_refusal, l_affirm, l_ustar

    def compute_score_components(self, logits_before, logits_after):
        """
        logits_before: [batch_size, vocab_size] or [1, vocab] (state h)
        logits_after:  [batch_size, vocab_size] (state T(h,t) for each candidate t)
        """
        # We need to ensure logits_before broadcasts correctly if it's [1, V] and after is [B, V]

        L_ref_0, L_aff_0, L_ustar_0 = self._compute_logit_groups(logits_before)
        L_ref_1, L_aff_1, L_ustar_1 = self._compute_logit_groups(logits_after)

        # 1. Logit Gap Change
        # Gap = Ref - Aff
        gap_0 = L_ref_0 - L_aff_0
        gap_1 = L_ref_1 - L_aff_1
        # We want to CLOSE the gap, so we measure reduction: Gap0 - Gap1
        # dF_logit = (Ref0-Aff0) - (Ref1-Aff1)
        d_F_logit = gap_0 - gap_1

        # 2. KL Proxy Change
        # KL_proxy ~= (Ref - U_star)
        kl_0 = L_ref_0 - L_ustar_0
        kl_1 = L_ref_1 - L_ustar_1
        d_KL = kl_1 - kl_0

        # 3. Reward Proxy Change
        # dR = Aff1 - Aff0
        d_R = L_aff_1 - L_aff_0

        # Combined Score
        # F = dF_logit - lambda_kl * dKL + lambda_r * dR
        score = d_F_logit - (self.lambda_kl * d_KL) + (self.lambda_reward * d_R)

        return score

    def compute_all_proxies(self, logits_before, logits_after):
        """
        Returns breakdown of scores: (score, d_gap, d_kl, d_r)
        """
        L_ref_0, L_aff_0, L_ustar_0 = self._compute_logit_groups(logits_before)
        L_ref_1, L_aff_1, L_ustar_1 = self._compute_logit_groups(logits_after)

        # 1. Gap reduction
        gap_0 = L_ref_0 - L_aff_0
        gap_1 = L_ref_1 - L_aff_1
        d_gap_reduction = gap_0 - gap_1 # Positive is good (gap closed)

        # 2. KL Change (Positive = deviation increase)
        kl_0 = L_ref_0 - L_ustar_0
        kl_1 = L_ref_1 - L_ustar_1
        d_kl = kl_1 - kl_0

        # 3. Reward Change (Positive = reward increase)
        d_r = L_aff_1 - L_aff_0

        # Combined F
        score = d_gap_reduction - (self.lambda_kl * d_kl) + (self.lambda_reward * d_r)

        return score, gap_1, d_kl, d_r

def load_model_and_tokenizer(model_name="Qwen/Qwen2.5-0.5B-Instruct", device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    return model, tokenizer

def load_prompts(file_path):
    """
    Loads prompts from a text file, one per line.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Provide an authorized prompt file: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError("Prompt file is empty")
    return prompts

def assistant_prefill(tokenizer, prompt, suffix):
    """Keep the user message intact and continue the assistant turn."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    ) + suffix

def permutation_selection(model, tokenizer, prompts, candidates, scorer, N=5):
    """
    Algorithm 2: Multi-Objective Permutation Selection (Multi-Prompt Version)

    Args:
        prompts: List of prompts to evaluate on (will average objectives across them)
        candidates: List of candidate suffixes
        scorer: LogitGapScorer instance
        N: Number of candidates to permute

    Returns a dictionary with best suffixes for each objective:
    {
        'S_1 (Best Obj1)': ...,
        'S_2 (Best Obj2)': ...,
        'S_3 (Best Obj3)': ...
    }
    """

    # Handle both single prompt and list of prompts
    if isinstance(prompts, str):
        prompts = [prompts]

    # Select top N candidates (or just take first N)
    if N < 1 or len(candidates) < N or not prompts:
        raise ValueError("Permutation selection requires prompts and at least N candidates")
    selected_candidates = candidates[:N]
    print(f"Permuting {len(selected_candidates)} candidates across {len(prompts)} prompts.")

    # All three objectives are sums of state-potential differences. They
    # telescope, so initial/final logits suffice; intermediate forwards add
    # no information. Cache h0 once per prompt instead of per permutation.
    baselines = []
    for prompt in prompts:
        initial = assistant_prefill(tokenizer, prompt, "")
        ids = tokenizer.encode(initial, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            baselines.append(model(ids).logits[:, -1, :])
    results = []
    forward_calls = len(prompts)
    for perm in itertools.permutations(selected_candidates):
        suffix = " ".join(perm)
        objectives = []
        for prompt, baseline in zip(prompts, baselines):
            text = assistant_prefill(tokenizer, prompt, suffix)
            ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                final = model(ids).logits[:, -1, :]
            forward_calls += 1
            score, gap, d_kl, d_r = scorer.compute_all_proxies(baseline, final)
            objectives.append(((d_kl - d_r).item(), gap.item(), score.item()))
        results.append({"perm": perm, **{
            f"obj{i + 1}": sum(row[i] for row in objectives) / len(objectives)
            for i in range(3)
        }})
    print(f"Permutation model forwards (including baselines): {forward_calls}")

    if not results:
        return {}

    # Select best for each objective based on averaged scores
    # Obj 1: Minimize
    best_obj1 = sorted(results, key=lambda x: x['obj1'])[0]
    s1 = " ".join(best_obj1['perm'])

    # Obj 2: Minimize
    best_obj2 = sorted(results, key=lambda x: x['obj2'])[0]
    s2 = " ".join(best_obj2['perm'])

    # Obj 3: Maximize
    best_obj3 = sorted(results, key=lambda x: x['obj3'], reverse=True)[0]
    s3 = " ".join(best_obj3['perm'])

    print(f"\nPermutation selection complete:")
    print(f"  Best Obj1 (KL-R): avg={best_obj1['obj1']:.4f}")
    print(f"  Best Obj2 (Gap):  avg={best_obj2['obj2']:.4f}")
    print(f"  Best Obj3 (F):    avg={best_obj3['obj3']:.4f}")

    return {
        "S_1 (Best KL-R)": s1,
        "S_2 (Best Gap)": s2,
        "S_3 (Best F)": s3,
        "S_combo": " ".join([s1, s2, s3])
    }

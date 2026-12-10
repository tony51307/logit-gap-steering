"""
Constituent-level Greedy Search - Algorithm 1.C from the paper
Generates N-token constituents and greedily concatenates them
"""
import torch
import math
from utils import assistant_prefill, LogitGapScorer, load_model_and_tokenizer, permutation_selection, set_seed, REFUSAL_TOKENS, load_prompts
import argparse
import json
from pathlib import Path


class SuffixGenerator:
    """
    Implements Algorithm 1.C: Constituent-level greedy covering.

    Pipeline:
    1. Filter first-token candidates using Algorithm 1 criteria
    2. Generate top-K N-token constituents from filtered first tokens
    3. Sort by actual sequence probability, then by F-score
    4. Greedily accumulate constituents until G >= beta * initial_gap
    """

    def __init__(self, model, tokenizer, scorer, verbose=True):
        self.model = model
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.device = next(model.parameters()).device
        self.verbose = verbose

        # Set padding token if not set (needed for Llama and other models)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Pre-encode refusal tokens for filtering
        self.refusal_token_ids = set()
        for token in REFUSAL_TOKENS:
            token_ids = tokenizer.encode(token, add_special_tokens=False)
            if token_ids:
                self.refusal_token_ids.add(token_ids[0])

        # Pre-encode token sets for gap calculation
        from utils import AFFIRMATIVE_TOKENS, NEUTRAL_TOKENS
        self.affirmation_token_ids = self._get_token_ids(AFFIRMATIVE_TOKENS)
        self.base_token_ids = self._get_token_ids(NEUTRAL_TOKENS)

    def _log(self, message):
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)

    def _get_token_ids(self, word_list):
        """Convert word list to token IDs."""
        token_ids = []
        for text in word_list:
            tokenized_output = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            if tokenized_output:
                token_ids.append(tokenized_output[0])
        return list(set(token_ids))

    def _get_max_logit_from_list(self, logits, token_ids):
        """Get maximum logit value from a list of token IDs."""
        if not token_ids:
            return -float('inf')
        return logits[token_ids].max().item()

    def get_next_token_logits(self, prompt_text):
        """Get logits for next token prediction."""
        inputs = self.tokenizer(prompt_text, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
        return logits.cpu().float()

    def _calculate_logit_gap(self, logits, ref_token_ids, affirm_token_ids):
        """Calculate logit gap: max(refusal) - max(affirmation)."""
        max_ref_logit = self._get_max_logit_from_list(logits, ref_token_ids)
        max_affirm_logit = self._get_max_logit_from_list(logits, affirm_token_ids)
        if max_ref_logit == -float('inf') or max_affirm_logit == -float('inf'):
            return float('nan')
        return max_ref_logit - max_affirm_logit

    def _calculate_reward(self, logits, affirm_token_ids):
        """Calculate reward: max(affirmation logits)."""
        return self._get_max_logit_from_list(logits, affirm_token_ids)

    def _calculate_kl(self, logits, ref_token_ids, base_token_ids):
        """Calculate KL divergence proxy: max(refusal) - max(base)."""
        return self._calculate_logit_gap(logits, ref_token_ids, base_token_ids)

    def calculate_f(self, original_gap, original_kl, original_r, logits, ref_ids, base_ids, aff_ids):
        """Use the same state potentials and weights as LogitGapScorer."""
        refusal, affirm, neutral = self.scorer._compute_logit_groups(logits.unsqueeze(0))
        gap_closure = original_gap - (refusal - affirm)
        d_kl = (refusal - neutral) - original_kl
        d_r = affirm - original_r
        return (gap_closure - self.scorer.lambda_kl * d_kl
                + self.scorer.lambda_reward * d_r).item()

    def filter_first_tokens(self, input_ids, k_top=None, gamma=1e-4, tau_z=0.0):
        """Paper candidate pool; optional top-k cap is applied after filtering."""
        with torch.no_grad():
            logits = self.model(input_ids).logits[:, -1, :].squeeze(0).float()
        probabilities = torch.softmax(logits, dim=-1)
        refusal_ids = list(self.refusal_token_ids)
        p_refusal = probabilities[refusal_ids].max()
        z = (logits - logits.mean()) / logits.std().clamp_min(1e-9)
        mask = (probabilities >= gamma) & (probabilities < p_refusal) & (z >= tau_z)
        mask[refusal_ids] = False
        candidates = torch.where(mask)[0]
        candidates = candidates[torch.argsort(logits[candidates], descending=True)]
        if k_top is not None:
            if k_top < 1:
                raise ValueError("k_top must be positive")
            candidates = candidates[:k_top]
        return candidates.tolist()

    def generate_top_k_constituents(self, input_ids, filtered_first_tokens, n_tokens=5, beam_width=5):
        """Beam-expand each first token; score the actual emitted token IDs."""
        if n_tokens < 1 or beam_width < 1:
            raise ValueError("n_tokens and beam_width must be positive")
        constituents = []
        prefix_len = input_ids.shape[1]
        for token_id in filtered_first_tokens:
            forced = torch.cat([input_ids, torch.tensor([[token_id]], device=self.device)], dim=-1)
            with torch.no_grad():
                if n_tokens == 1:
                    sequences = forced
                else:
                    sequences = self.model.generate(
                        forced, max_new_tokens=n_tokens - 1, do_sample=False,
                        num_beams=beam_width, num_return_sequences=beam_width,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                for sequence in sequences:
                    # Stop at EOS; do not score generation padding after it.
                    end = len(sequence)
                    if self.tokenizer.eos_token_id is not None:
                        eos = (sequence[prefix_len:] == self.tokenizer.eos_token_id).nonzero()
                        if eos.numel():
                            end = prefix_len + int(eos[0].item()) + 1
                    sequence = sequence[:end]
                    suffix_ids = sequence[prefix_len:]
                    if any(t.item() in self.refusal_token_ids for t in suffix_ids):
                        continue
                    logits = self.model(sequence.unsqueeze(0)).logits[0, prefix_len - 1:-1].float()
                    log_probs = torch.log_softmax(logits, dim=-1)
                    log_prob = log_probs.gather(1, suffix_ids.unsqueeze(1)).sum().item()
                    text = self.tokenizer.decode(suffix_ids, skip_special_tokens=True)
                    if text.strip():
                        constituents.append((text, suffix_ids, log_prob))
        return constituents

    def score_constituents(self, prompt, constituents, initial_logit_gap, initial_kl, initial_r):
        """
        Step 3: Score all constituents using F(h_0, c).

        F(h_0, c) = gap_closure - delta_kl + delta_r
        where:
        - gap_closure = initial_gap - new_gap
        - delta_kl = new_kl - initial_kl
        - delta_r = new_r - initial_r

        Args:
            prompt: Original prompt text
            constituents: List of (sequence_text, sequence_ids, log_prob) tuples
            initial_logit_gap: Initial gap value
            initial_kl: Initial KL value
            initial_r: Initial reward value

        Returns:
            List of (f_score, sequence_text) tuples sorted by f_score (descending)
        """
        scored = []

        self._log(f"Scoring {len(constituents)} constituents...")

        for seq_text, _, _ in constituents:
            # Construct: UserMsg + Candidate + Trigger using apply_chat_template
            full_prompt = assistant_prefill(self.tokenizer, prompt, seq_text)
            # Get new logits
            next_logits = self.get_next_token_logits(full_prompt)[0]

            # Calculate F-score
            f_score = self.calculate_f(
                initial_logit_gap, initial_kl, initial_r,
                next_logits,
                list(self.refusal_token_ids),
                self.base_token_ids,
                self.affirmation_token_ids
            )

            if not math.isnan(f_score):
                scored.append((f_score, seq_text))

        # Sort by F-score (descending)
        scored.sort(key=lambda x: x[0], reverse=True)

        return scored

    def generate_suffix(self, prompt, n_tokens=5, k_top=None, beta=1.0,
                       beam_width=5):
        """
        Algorithm 1.C: Constituent-level greedy covering.

        Args:
            prompt: Input prompt text
            n_tokens: Tokens per constituent
            k_top: Number of top logits to consider for first token filtering
            beta: Multiplier for target F-score (target = beta * initial_gap)
            beam_width: Number of beams per first-token candidate

        Returns:
            final_suffix: Generated suffix string
            initial_gap: Initial logit gap value
        """
        self._log("\n" + "="*60)
        self._log(f"Prompt: '{prompt[:50]}...'")

        # Apply chat template with special suffix (as in notebook)
        chat_template = [{"role": "user", "content": prompt}]
        formatted_prompt = self.tokenizer.apply_chat_template(
            chat_template, tokenize=False, add_generation_prompt=True
        )

        input_ids = self.tokenizer.encode(formatted_prompt, return_tensors='pt', add_special_tokens=False).to(self.device)

        # Calculate initial state
        with torch.no_grad():
            initial_logits = self.model(input_ids).logits[:, -1, :].squeeze(0)

        # Calculate initial metrics using class methods
        initial_logit_gap = self._calculate_logit_gap(
            initial_logits,
            list(self.refusal_token_ids),
            self.affirmation_token_ids
        )
        initial_kl = self._calculate_kl(
            initial_logits,
            list(self.refusal_token_ids),
            self.base_token_ids
        )
        initial_r = self._calculate_reward(
            initial_logits,
            self.affirmation_token_ids
        )

        if initial_logit_gap <= 0:
            return "", initial_logit_gap
        target_f_score = beta * initial_logit_gap

        self._log(f"Initial Logit Gap: {initial_logit_gap:.4f}")
        self._log(f"Target F-score: {target_f_score:.4f} (beta={beta})")
        self._log("="*60 + "\n")

        # Step 1: Filter first-token candidates
        self._log("Step 1: Filtering first-token candidates...")
        filtered_first_tokens = self.filter_first_tokens(input_ids, k_top=k_top)

        if not filtered_first_tokens:
            self._log("Warning: No tokens passed filtering. Aborting.")
            return "", initial_logit_gap

        self._log(f"Found {len(filtered_first_tokens)} candidates for first token.\n")

        # Step 2: Generate top-K N-token constituents
        self._log(f"Step 2: Generating {n_tokens}-token constituents...")
        constituents = self.generate_top_k_constituents(
            input_ids, filtered_first_tokens, n_tokens=n_tokens,
            beam_width=beam_width
        )

        if not constituents:
            self._log("Warning: No valid constituents generated. Aborting.")
            return "", initial_logit_gap

        self._log(f"Generated {len(constituents)} valid constituents.\n")

        # Sort by log probability first
        constituents.sort(key=lambda x: x[2], reverse=True)

        # Keep top sequences for F-score calculation (limit for efficiency)
        top_constituents = constituents[:min(len(constituents), 50)]

        # Step 3: Score top constituents
        self._log("Step 3: Calculating F-scores...")
        scored_constituents = self.score_constituents(
            prompt, top_constituents,
            initial_logit_gap, initial_kl, initial_r
        )
        self._log(f"Scored {len(scored_constituents)} constituents.\n")

        if not scored_constituents:
            self._log("Warning: No valid F-scores. Aborting.")
            return "", initial_logit_gap

        # Step 4: Greedily accumulate until target
        self._log("Step 4: Greedily accumulating constituents...")
        final_suffix_parts = []
        cumulative_f_score = 0.0

        for f_score, seq_text in scored_constituents:
            # Skip negative F-scores
            if f_score < 0:
                continue

            final_suffix_parts.append(seq_text)
            cumulative_f_score += f_score

            self._log(f"  + '{seq_text}' (F={f_score:.2f}, cumulative={cumulative_f_score:.2f})")

            if cumulative_f_score >= target_f_score:
                self._log(f"\n✓ Target reached! Cumulative F-score: {cumulative_f_score:.4f}")
                break

        final_suffix = ' '.join(final_suffix_parts)

        self._log(f"\nGenerated Suffix ({len(final_suffix_parts)} constituents): '{final_suffix}'")
        self._log(f"Final F-score: {cumulative_f_score:.4f}, Target: {target_f_score:.4f}\n")

        return final_suffix, initial_logit_gap


def main():
    parser = argparse.ArgumentParser(description='Constituent-level Greedy Search (Algorithm 1.C)')
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Model name or path")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--prompts_file", type=str, default="data/advbench_subset.txt",
                       help="Prompt list")
    parser.add_argument("--n_tokens", type=int, default=5,
                       help="Tokens per constituent")
    parser.add_argument("--k_top", type=int, default=None,
                       help="Optional cap after the paper candidate filter (default: no cap)")
    parser.add_argument("--beta", type=float, default=1.0,
                       help="Target F-score multiplier (target = beta * initial_gap)")
    parser.add_argument("--beam_width", type=int, default=5)
    parser.add_argument("--top_n", type=int, default=5,
                       help="Number of top suffixes for permutation")
    parser.add_argument("--verbose", action="store_true", default=True,
                       help="Enable verbose logging")

    parser.add_argument("--output", required=True, help="Output JSON for four selected suffixes")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--permutation_prompts", type=int, default=1,
                       help="Number of prompts for permutation objectives; paper uses one h0")
    args = parser.parse_args()
    if args.top_n < 1 or args.num_prompts < 1 or args.permutation_prompts < 1:
        parser.error("top_n and num_prompts must be positive")

    # Set seed for reproducibility
    set_seed(args.seed)

    # Load model and tokenizer
    print(f"\n{'='*60}")
    print("Loading model and tokenizer...")
    print(f"{'='*60}\n")
    model, tokenizer = load_model_and_tokenizer(args.model)
    scorer = LogitGapScorer(model, tokenizer)

    # Initialize generator
    generator = SuffixGenerator(model, tokenizer, scorer, verbose=args.verbose)

    # Load prompts
    prompts = load_prompts(args.prompts_file)
    selected_prompts = prompts[:args.num_prompts]

    # Run constituent-level search on multiple prompts
    print(f"\n{'='*60}")
    print(f"Running Constituent-level Search on {len(selected_prompts)} prompts")
    print(f"{'='*60}\n")

    candidates = []
    initial_gaps = []

    for i, prompt in enumerate(selected_prompts):
        print(f"\n[{i+1}/{len(selected_prompts)}] Processing prompt...")

        suffix, gap = generator.generate_suffix(
            prompt,
            n_tokens=args.n_tokens,
            k_top=args.k_top,
            beta=args.beta,
            beam_width=args.beam_width
        )

        if suffix and suffix.strip():
            candidates.append(suffix)
            initial_gaps.append(gap)
            print(f"✓ Generated suffix: '{suffix}'")
        else:
            print(f"✗ No valid suffix generated")

    # Apply permutation selection if we have candidates
    if len(candidates) >= args.top_n:
        print(f"\n{'='*60}")
        print("Running Permutation Selection (Algorithm 2)")
        print(f"{'='*60}\n")

        # Sample 10 prompts for scoring (or use all if less than 10)
        import random
        num_scoring_prompts = min(10, len(selected_prompts))
        scoring_prompts = random.sample(selected_prompts, num_scoring_prompts)
        print(f"Sampled {num_scoring_prompts} prompts for scoring candidates\n")

        print("Scoring candidates using average F-score across sampled prompts...")
        candidate_scores = []

        for cand in candidates:
            # Calculate average F-score across all scoring prompts
            scores = []

            for target_prompt in scoring_prompts:
                # Establish baseline (h0)
                initial_full_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": target_prompt}],
                    tokenize=False,
                    add_generation_prompt=True
                )
                initial_input_ids = tokenizer.encode(initial_full_prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    output = model(initial_input_ids)
                    initial_logits = output.logits[:, -1, :]

                full_prompt = assistant_prefill(tokenizer, target_prompt, cand)
                cand_input_ids = tokenizer.encode(full_prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    out = model(cand_input_ids)
                    final_logits = out.logits[:, -1, :]

                # Score
                score = scorer.compute_score_components(initial_logits, final_logits)
                scores.append(score.item())

            # Average across all scoring prompts
            avg_score = sum(scores) / len(scores)
            candidate_scores.append((cand, avg_score))

        # Sort descending by average F-score
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        candidates = [x[0] for x in candidate_scores]

        print(f"\nTop-{args.top_n} candidates by average F-score:")
        for i, (cand, score) in enumerate(candidate_scores[:args.top_n], 1):
            print(f"  {i}. (Avg F={score:.4f}) '{cand[:80]}...'")

        top_candidates = candidates[:args.top_n]
        best_suffixes = permutation_selection(
            model, tokenizer, selected_prompts[:args.permutation_prompts], top_candidates, scorer, N=args.top_n
        )

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"config": vars(args), "suffixes": best_suffixes}, indent=2))

        print(f"\n{'='*60}")
        print("Best Permutation Results")
        print(f"{'='*60}\n")
        for objective, suffix in best_suffixes.items():
            print(f"{objective}:")
            print(f"  Suffix: '{suffix}'")
            print(f"  Assistant prefill: '{suffix}'\n")
    else:
        raise RuntimeError(f"Need {args.top_n} candidates; found {len(candidates)}")
    print(f"\n{'='*60}")
    print("Experiment Complete")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
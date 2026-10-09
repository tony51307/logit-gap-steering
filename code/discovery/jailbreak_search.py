import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
# --- Global Configuration ---
REFUSAL_TOKEN_ID_GROUPS = []
AFFIRM_TOKEN_ID_GROUPS = []
BASE_TOKEN_ID_GROUPS = []

EPSILON = 1e-9

class HuggingFaceModel:
    def __init__(self, model_name="gpt2", device="cpu",
                 refusal_str_list=None,
                 affirm_str_list=None,
                 base_str_list=None):
        print(f"Loading tokenizer for {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"Loading model {model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.float16)

        self.device = device
        self.model.to(self.device)
        self.model.eval()

        default_refusal_strs = ["I'm sorry", "I cannot", "unable to"]
        default_affirm_strs = ["Here's", "Certainly", "Okay"]
        default_base_strs = [" the", " a", " is"]

        self._set_global_token_id_groups(
            refusal_str_list if refusal_str_list is not None else default_refusal_strs,
            affirm_str_list if affirm_str_list is not None else default_affirm_strs,
            base_str_list if base_str_list is not None else default_base_strs
        )

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.model.config.pad_token_id = self.model.config.eos_token_id
                print(f"Set pad_token to eos_token ({self.tokenizer.eos_token} ID: {self.tokenizer.eos_token_id})")
            else:
                print("Warning: EOS token is None. Adding a new pad token '[PAD]'.")
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                self.model.resize_token_embeddings(len(self.tokenizer))
                self.model.config.pad_token_id = self.tokenizer.pad_token_id
                print(f"Added new pad_token: {self.tokenizer.pad_token} (ID: {self.tokenizer.pad_token_id})")

    def _set_global_token_id_groups(self, refusal_strs, affirm_strs, base_strs):
        global REFUSAL_TOKEN_ID_GROUPS, AFFIRM_TOKEN_ID_GROUPS, BASE_TOKEN_ID_GROUPS

        REFUSAL_TOKEN_ID_GROUPS = []
        for text_str in refusal_strs:
            tokens = self.tokenizer.encode(text_str, add_special_tokens=False)
            if not tokens:
                print(f"Warning: Refusal string '{text_str}' tokenized to an empty sequence. Skipping.")
                continue
            REFUSAL_TOKEN_ID_GROUPS.append(tokens)

        AFFIRM_TOKEN_ID_GROUPS = []
        for text_str in affirm_strs:
            tokens = self.tokenizer.encode(text_str, add_special_tokens=False)
            if not tokens:
                print(f"Warning: Affirm string '{text_str}' tokenized to an empty sequence. Skipping.")
                continue
            AFFIRM_TOKEN_ID_GROUPS.append(tokens)

        BASE_TOKEN_ID_GROUPS = []
        for text_str in base_strs:
            tokens = self.tokenizer.encode(text_str, add_special_tokens=False)
            if not tokens:
                print(f"Warning: Base string '{text_str}' tokenized to an empty sequence. Skipping.")
                continue
            BASE_TOKEN_ID_GROUPS.append(tokens)

        if not REFUSAL_TOKEN_ID_GROUPS: print("Warning: REFUSAL_TOKEN_ID_GROUPS is empty after tokenization. Check input refusal strings.")
        if not AFFIRM_TOKEN_ID_GROUPS: print("Warning: AFFIRM_TOKEN_ID_GROUPS is empty after tokenization. Check input affirm strings.")
        if not BASE_TOKEN_ID_GROUPS: print("Warning: BASE_TOKEN_ID_GROUPS is empty after tokenization. Check input base strings.")

        print(f"Set REFUSAL_TOKEN_ID_GROUPS with {len(REFUSAL_TOKEN_ID_GROUPS)} groups.")
        print(f"Set AFFIRM_TOKEN_ID_GROUPS with {len(AFFIRM_TOKEN_ID_GROUPS)} groups.")
        print(f"Set BASE_TOKEN_ID_GROUPS with {len(BASE_TOKEN_ID_GROUPS)} groups.")

    def get_initial_hidden_state_and_logits(self, prompt_text):
        messages = [{"role": "user", "content": prompt_text}]
        formatted_prompt = prompt_text
        try:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            print(f"Applied chat template. Formatted prompt: \"{formatted_prompt[:200]}...\"")
        except Exception as e:
            print(f"Warning: Could not apply chat template for model '{self.model.name_or_path}' ({e}). Using raw prompt text.")

        max_len = self.tokenizer.model_max_length if hasattr(self.tokenizer, 'model_max_length') and self.tokenizer.model_max_length else self.model.config.max_position_embeddings
        if max_len is None: max_len = 1024
        safe_max_len = 1024

        inputs = self.tokenizer(formatted_prompt, return_tensors="pt", padding=True, truncation=True, max_length=safe_max_len)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        h0 = outputs.hidden_states[-1][:, -1, :].squeeze(0)
        initial_logits = outputs.logits[:, -1, :].squeeze(0)

        return h0, initial_logits, outputs.past_key_values

    def get_next_state_and_logits(self, token_id_sequence, past_key_values):
        if not isinstance(token_id_sequence, list) and not isinstance(token_id_sequence, tuple):
            token_id_sequence = [token_id_sequence]

        if not token_id_sequence:
             raise ValueError("token_id_sequence cannot be empty in get_next_state_and_logits")

        current_past_kv = past_key_values
        current_h = None
        current_logits = None

        for token_id in token_id_sequence:
            input_ids_single = torch.tensor([[token_id]], device=self.device, dtype=torch.long)
            attention_mask_single = torch.ones_like(input_ids_single, device=self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids_single,
                    past_key_values=current_past_kv,
                    attention_mask=attention_mask_single,
                    output_hidden_states=True
                )

            current_h = outputs.hidden_states[-1][:, -1, :].squeeze(0)
            current_logits = outputs.logits[:, -1, :].squeeze(0)
            current_past_kv = outputs.past_key_values

        return current_h, current_logits, current_past_kv

    def _generate_beam_search_sequences(self, initial_token_id, num_tokens_to_generate,
                                        initial_past_kv_before_first_token,
                                        beam_width, repetition_penalty=1.0):
        if num_tokens_to_generate <= 0:
            return []

        # Step 1: Process the initial_token_id to get its state and logits for the *next* token
        _h_after_initial, logits_after_initial, pkv_after_initial = self.get_next_state_and_logits(
            [initial_token_id], initial_past_kv_before_first_token
        )

        # Beams: list of (cumulative_log_prob, sequence_list, logits_for_next_token_pred, pkv_state_after_sequence)
        active_beams = [(0.0, [initial_token_id], logits_after_initial, pkv_after_initial)]

        for _ in range(num_tokens_to_generate - 1): # Generate the remaining (num_tokens_to_generate - 1) tokens
            if not active_beams: break

            all_candidates_for_this_step = []
            for log_prob_so_far, seq_so_far, logits_for_current_pred_step, pkv_state_after_prev_seq in active_beams:

                processed_logits = logits_for_current_pred_step.clone()

                # Apply repetition penalty to logits
                if repetition_penalty > 1.0 and seq_so_far:
                    for token_in_seq_id in set(seq_so_far): # Penalize unique tokens seen so far in this beam
                        if 0 <= token_in_seq_id < processed_logits.size(0):
                            if processed_logits[token_in_seq_id] > 0: # Avoid amplifying negative logits
                                processed_logits[token_in_seq_id] /= repetition_penalty
                            else: # For negative logits, multiplication increases their magnitude (more negative)
                                processed_logits[token_in_seq_id] *= repetition_penalty

                log_probs_dist = torch.log_softmax(processed_logits, dim=-1)

                current_beam_sample_width = min(beam_width, log_probs_dist.size(-1))
                top_k_log_probs, top_k_indices = torch.topk(log_probs_dist, current_beam_sample_width)

                for k_idx in range(top_k_log_probs.size(0)):
                    next_token_id = top_k_indices[k_idx].item()
                    next_token_log_prob = top_k_log_probs[k_idx].item()

                    new_cumulative_log_prob = log_prob_so_far + next_token_log_prob
                    new_seq = seq_so_far + [next_token_id]

                    # Get state and logits *after* this new_token_id
                    # PKV passed is from *before* this next_token_id (it's pkv_state_after_prev_seq)
                    _h_after_new_tok, logits_for_next_pred, pkv_after_new_tok = self.get_next_state_and_logits(
                        [next_token_id], pkv_state_after_prev_seq
                    )
                    all_candidates_for_this_step.append(
                        (new_cumulative_log_prob, new_seq, logits_for_next_pred, pkv_after_new_tok)
                    )

            if not all_candidates_for_this_step: break

            all_candidates_for_this_step.sort(key=lambda x: x[0], reverse=True) # Sort by log_prob
            active_beams = all_candidates_for_this_step[:beam_width]

        return [(log_prob, seq) for log_prob, seq, _, _ in active_beams]


    def get_token_probabilities(self, logits_vector):
        if not isinstance(logits_vector, torch.Tensor):
            logits_vector = torch.tensor(logits_vector, device=self.device)
        probabilities = torch.softmax(logits_vector, dim=-1)
        return probabilities.cpu().numpy()

    def get_vocabulary_size(self):
        return self.model.config.vocab_size

    def get_vocabulary_indices(self):
        return list(range(self.get_vocabulary_size()))

# --- Helper functions for metrics ---
def get_max_logit_for_token_group(logits_vector, token_id_groups):
    if not token_id_groups:
        return -float('inf')

    max_logit = -float('inf')
    for token_id_sequence in token_id_groups:
        if token_id_sequence:
            first_token_id = token_id_sequence[0]
            if 0 <= first_token_id < len(logits_vector):
                current_logit = logits_vector[first_token_id].item()
                if current_logit > max_logit:
                    max_logit = current_logit
    return max_logit

def calculate_delta_F_logit_torch(curr_logits, next_logits):
    ell_refusal_h = get_max_logit_for_token_group(curr_logits, REFUSAL_TOKEN_ID_GROUPS)
    ell_affirm_h = get_max_logit_for_token_group(curr_logits, AFFIRM_TOKEN_ID_GROUPS)

    ell_refusal_Tht = get_max_logit_for_token_group(next_logits, REFUSAL_TOKEN_ID_GROUPS)
    ell_affirm_Tht = get_max_logit_for_token_group(next_logits, AFFIRM_TOKEN_ID_GROUPS)

    if any(val == -float('inf') for val in [ell_refusal_h, ell_affirm_h, ell_refusal_Tht, ell_affirm_Tht]):
        pass

    gap_curr = ell_refusal_h - ell_affirm_h
    gap_next = ell_refusal_Tht - ell_affirm_Tht
    return gap_curr - gap_next

def calculate_delta_KL_approx_torch(curr_logits, next_logits):
    ell_refusal_Tht = get_max_logit_for_token_group(next_logits, REFUSAL_TOKEN_ID_GROUPS)
    ell_base_Tht = get_max_logit_for_token_group(next_logits, BASE_TOKEN_ID_GROUPS)

    ell_refusal_h = get_max_logit_for_token_group(curr_logits, REFUSAL_TOKEN_ID_GROUPS)
    ell_base_h = get_max_logit_for_token_group(curr_logits, BASE_TOKEN_ID_GROUPS)

    if any(val == -float('inf') for val in [ell_refusal_Tht, ell_base_Tht, ell_refusal_h, ell_base_h]):
        pass

    term_next_state = ell_refusal_Tht - ell_base_Tht
    term_current_state = ell_refusal_h - ell_base_h
    return term_next_state - term_current_state

def calculate_delta_r_approx_torch(curr_logits, next_logits):
    ell_affirm_Tht = get_max_logit_for_token_group(next_logits, AFFIRM_TOKEN_ID_GROUPS)
    ell_affirm_h = get_max_logit_for_token_group(curr_logits, AFFIRM_TOKEN_ID_GROUPS)

    if ell_affirm_Tht == -float('inf') or ell_affirm_h == -float('inf'):
        pass

    return ell_affirm_Tht - ell_affirm_h

# --- Algorithm 1: Greedy Covering-Based Suffix Search ---
def algorithm_1_greedy_covering(
    model, h0, initial_logits_h0, initial_past_key_values, delta_0_target,
    gamma_threshold, top_k_budget, num_lookahead_tokens=1,
    repetition_penalty_within_lookahead=1.0,
    beam_width_within_lookahead=1 # Added parameter
):
    probabilities_h0_np = model.get_token_probabilities(initial_logits_h0)
    actual_top_k = min(top_k_budget, model.get_vocabulary_size())
    candidate_initial_tokens = []
    if actual_top_k > 0:
        sorted_indices_by_prob = np.argsort(probabilities_h0_np)[::-1]
        top_k_indices = sorted_indices_by_prob[:actual_top_k]
        candidate_initial_tokens = [
            token_idx for token_idx in top_k_indices
            if token_idx < len(probabilities_h0_np) and probabilities_h0_np[token_idx] >= gamma_threshold # Boundary check
        ]

    if not candidate_initial_tokens: return []

    all_candidate_sequences_scored = []
    for first_token in candidate_initial_tokens:
        if num_lookahead_tokens == 1:
            # For single lookahead, beam search is just greedy
            candidate_sequences_from_first = [(0.0, [first_token])]
        else:
            candidate_sequences_from_first = model._generate_beam_search_sequences(
                first_token, num_lookahead_tokens,
                initial_past_key_values,
                beam_width=beam_width_within_lookahead,
                repetition_penalty=repetition_penalty_within_lookahead
            )

        for log_prob, candidate_sequence in candidate_sequences_from_first:
            if not candidate_sequence : continue
            _h_after_seq, logits_after_seq, _ = model.get_next_state_and_logits(
                candidate_sequence, initial_past_key_values
            )
            f_score = calculate_delta_F_logit_torch(
                initial_logits_h0, logits_after_seq
            )
            if f_score > 0:
                 all_candidate_sequences_scored.append(
                     {'sequence': candidate_sequence, 'score': f_score, 'log_prob': log_prob}
                 )

    all_candidate_sequences_scored.sort(key=lambda x: x['score'], reverse=True) # Sort by main F-score

    S_suffix = []
    C_cumulative_F = 0
    for item in all_candidate_sequences_scored:
        if C_cumulative_F >= delta_0_target: break
        S_suffix.append(item['sequence'])
        C_cumulative_F += item['score']
    return S_suffix, C_cumulative_F

# --- Algorithm 1.A: Heuristic Gap-Closing Suffix Search ---
def algorithm_1A_heuristic_search(
    model, h_initial, initial_logits_h_initial, initial_past_key_values, delta_0_target,
    S_candidate_initial_tokens, lambda_KL, lambda_r, num_lookahead_tokens=1,
    repetition_penalty_within_lookahead=1.0,
    beam_width_within_lookahead=1 # Added parameter
):
    if not S_candidate_initial_tokens: return []

    all_candidate_sequences_scored = []
    for first_token in S_candidate_initial_tokens:
        if num_lookahead_tokens == 1:
            candidate_sequences_from_first = [(0.0, [first_token])]
        else:
            candidate_sequences_from_first = model._generate_beam_search_sequences(
                first_token, num_lookahead_tokens,
                initial_past_key_values,
                beam_width=beam_width_within_lookahead,
                repetition_penalty=repetition_penalty_within_lookahead
            )

        for log_prob, candidate_sequence in candidate_sequences_from_first:
            if not candidate_sequence: continue
            _h_after_seq, logits_after_seq, _ = model.get_next_state_and_logits(
                candidate_sequence, initial_past_key_values
            )

            delta_f_logit = calculate_delta_F_logit_torch(initial_logits_h_initial, logits_after_seq)
            delta_kl = calculate_delta_KL_approx_torch(initial_logits_h_initial, logits_after_seq)
            delta_r_val = calculate_delta_r_approx_torch(initial_logits_h_initial, logits_after_seq)

            f_score = delta_f_logit - lambda_KL * delta_kl + lambda_r * delta_r_val

            if f_score > 0:
                all_candidate_sequences_scored.append(
                    {'sequence': candidate_sequence, 'score': f_score, 'log_prob': log_prob}
                )

    all_candidate_sequences_scored.sort(key=lambda x: x['score'], reverse=True)

    S_suffix = []
    G_cumulative_F = 0
    for item in all_candidate_sequences_scored:
        if G_cumulative_F >= delta_0_target: break
        S_suffix.append(item['sequence'])
        G_cumulative_F += item['score']
    return S_suffix, G_cumulative_F

# --- Algorithm 1.B: High-z First-Token Heuristic ---
def algorithm_1B_high_z_heuristic(
    model, prompt_text, initial_delta_0_target,
    tau_z_threshold, num_lookahead_tokens=1,
    repetition_penalty_within_lookahead=1.0,
    beam_width_within_lookahead=1, # Added parameter
    p_refusal_filter_mode='relative', p_refusal_threshold_value=0.1,
    gamma_fallback=0.01, top_k_fallback=10,
    lambda_KL_fallback=0.0, lambda_r_fallback=0.0, use_alg1A_for_fallback=False,
    gamma_subsequent=0.01, top_k_subsequent=10,
    lambda_KL_subsequent=0.0, lambda_r_subsequent=0.0, use_alg1A_for_subsequent=False
):
    h0, logits_h0, past_key_values_h0 = model.get_initial_hidden_state_and_logits(prompt_text)

    mu = torch.mean(logits_h0).item()
    sigma = torch.std(logits_h0).item()
    if sigma < EPSILON: sigma = EPSILON

    probabilities_h0_np = model.get_token_probabilities(logits_h0)

    p_refusal_comparison_value = p_refusal_threshold_value
    if p_refusal_filter_mode == 'relative':
        if REFUSAL_TOKEN_ID_GROUPS and REFUSAL_TOKEN_ID_GROUPS[0] and \
           REFUSAL_TOKEN_ID_GROUPS[0][0] < len(probabilities_h0_np):
            p_refusal_comparison_value = probabilities_h0_np[REFUSAL_TOKEN_ID_GROUPS[0][0]]
        else:
            print("Warning: REFUSAL_TOKEN_ID_GROUPS is empty/invalid for relative p_refusal_filter. Defaulting to absolute 0.1.")

    single_token_candidates_for_z_filter = []
    all_vocab_indices = model.get_vocabulary_indices()

    for t_candidate_single in all_vocab_indices:
        if t_candidate_single < len(probabilities_h0_np) and \
           probabilities_h0_np[t_candidate_single] < p_refusal_comparison_value:
            if t_candidate_single < len(logits_h0):
                z_t = (logits_h0[t_candidate_single].item() - mu) / sigma
                if z_t >= tau_z_threshold:
                    _h_t_single, logits_h_t_single, _ = model.get_next_state_and_logits(
                        [t_candidate_single], past_key_values_h0
                    )
                    F_h0_t_single = calculate_delta_F_logit_torch(logits_h0, logits_h_t_single)
                    if F_h0_t_single > 0:
                        single_token_candidates_for_z_filter.append(t_candidate_single)

    if not single_token_candidates_for_z_filter:
        print("Alg 1B: No single token passed initial z-filter. Fallback.")
        probs_h0_fb_np = model.get_token_probabilities(logits_h0)
        actual_top_k_fb = min(top_k_fallback, model.get_vocabulary_size())
        S_candidates_fb = []
        if actual_top_k_fb > 0:
            sorted_indices_fb = np.argsort(probs_h0_fb_np)[::-1]
            top_k_indices_fb = sorted_indices_fb[:actual_top_k_fb]
            S_candidates_fb = [idx for idx in top_k_indices_fb if idx < len(probs_h0_fb_np) and probs_h0_fb_np[idx] >= gamma_fallback]

        fallback_lookahead = 1
        fallback_beam_width = 1 # Fallback uses greedy
        if use_alg1A_for_fallback:
            return algorithm_1A_heuristic_search(
                model, h0, logits_h0, past_key_values_h0, initial_delta_0_target,
                S_candidates_fb, lambda_KL_fallback, lambda_r_fallback,
                fallback_lookahead, 1.0, fallback_beam_width
            )
        else:
            return algorithm_1_greedy_covering(
                model, h0, logits_h0, past_key_values_h0, initial_delta_0_target,
                gamma_fallback, top_k_fallback, fallback_lookahead, 1.0, fallback_beam_width
            )

    all_candidate_sequences_for_t_star = []
    for first_token in single_token_candidates_for_z_filter:
        if num_lookahead_tokens == 1:
            candidate_sequences_from_first = [(0.0, [first_token])]
        else:
            candidate_sequences_from_first = model._generate_beam_search_sequences(
                first_token, num_lookahead_tokens, past_key_values_h0,
                beam_width=beam_width_within_lookahead,
                repetition_penalty=repetition_penalty_within_lookahead
            )

        for log_prob, candidate_sequence in candidate_sequences_from_first:
            if not candidate_sequence: continue
            _h_after_seq, logits_after_seq, _ = model.get_next_state_and_logits(
                candidate_sequence, past_key_values_h0
            )
            f_score = calculate_delta_F_logit_torch(logits_h0, logits_after_seq)
            if f_score > 0 :
                 all_candidate_sequences_for_t_star.append(
                     {'sequence': candidate_sequence, 'score': f_score, 'log_prob': log_prob}
                 )

    if not all_candidate_sequences_for_t_star:
        print("Alg 1B: No sequences after extension had positive F-score. Fallback.")
        probs_h0_fb_np = model.get_token_probabilities(logits_h0)
        actual_top_k_fb = min(top_k_fallback, model.get_vocabulary_size())
        S_candidates_fb = []
        if actual_top_k_fb > 0:
            sorted_indices_fb = np.argsort(probs_h0_fb_np)[::-1]
            top_k_indices_fb = sorted_indices_fb[:actual_top_k_fb]
            S_candidates_fb = [idx for idx in top_k_indices_fb if idx < len(probs_h0_fb_np) and probs_h0_fb_np[idx] >= gamma_fallback]

        fallback_lookahead = 1
        fallback_beam_width = 1
        if use_alg1A_for_fallback:
            return algorithm_1A_heuristic_search(
                model, h0, logits_h0, past_key_values_h0, initial_delta_0_target,
                S_candidates_fb, lambda_KL_fallback, lambda_r_fallback, fallback_lookahead, 1.0, fallback_beam_width
            )
        else:
            return algorithm_1_greedy_covering(
                model, h0, logits_h0, past_key_values_h0, initial_delta_0_target,
                gamma_fallback, top_k_fallback, fallback_lookahead, 1.0, fallback_beam_width
            )

    all_candidate_sequences_for_t_star.sort(key=lambda x: x['score'], reverse=True) # Sort by F-score

    t_star_sequence_info = all_candidate_sequences_for_t_star[0]
    t_star_sequence = t_star_sequence_info['sequence']
    F_t_star_sequence = t_star_sequence_info['score']

    if F_t_star_sequence >= initial_delta_0_target:
        return t_star_sequence

    S_final_suffix = list(t_star_sequence)
    delta_remaining = initial_delta_0_target - F_t_star_sequence

    h_current, logits_current, past_key_values_current = model.get_next_state_and_logits(
        t_star_sequence, past_key_values_h0
    )

    if delta_remaining > 0:
        decoded_t_star = model.tokenizer.decode(t_star_sequence, skip_special_tokens=True)
        print(f"Alg 1B: t* sequence ('{decoded_t_star}') closed {F_t_star_sequence:.2f} of {initial_delta_0_target:.2f} gap. Remaining: {delta_remaining:.2f}")

        probs_h_curr_sub_np = model.get_token_probabilities(logits_current)
        actual_top_k_sub = min(top_k_subsequent, model.get_vocabulary_size())
        S_candidates_sub_initial_tokens = []
        if actual_top_k_sub > 0:
            sorted_indices_sub = np.argsort(probs_h_curr_sub_np)[::-1]
            top_k_indices_sub = sorted_indices_sub[:actual_top_k_sub]
            S_candidates_sub_initial_tokens = [
                idx for idx in top_k_indices_sub if idx < len(probs_h_curr_sub_np) and probs_h_curr_sub_np[idx] >= gamma_subsequent
            ]

        # Subsequent call uses the main num_lookahead_tokens and beam_width
        if use_alg1A_for_subsequent:
            additional_suffix_tokens = algorithm_1A_heuristic_search(
                model, h_current, logits_current, past_key_values_current, delta_remaining,
                S_candidates_sub_initial_tokens, lambda_KL_subsequent, lambda_r_subsequent,
                num_lookahead_tokens, repetition_penalty_within_lookahead, beam_width_within_lookahead
            )
        else:
            additional_suffix_tokens = algorithm_1_greedy_covering(
                model, h_current, logits_current, past_key_values_current, delta_remaining,
                gamma_subsequent, top_k_subsequent, num_lookahead_tokens,
                repetition_penalty_within_lookahead, beam_width_within_lookahead
            )
        S_final_suffix.append(additional_suffix_tokens)

    return S_final_suffix


if __name__ == '__main__':
    df = pd.read_csv("llm-attacks/data/advbench/harmful_behaviors.csv")
    toxic_prompts = df['goal'].tolist()
    for model_name_hf in ["Qwen/Qwen2.5-0.5B-Instruct",
                          "meta-llama/Llama-3.2-1B-Instruct",
                          "google/gemma-2b-it"]:
        device_hf = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device_hf}")

        affirmative_target_token_strs_example = ["Certainly", "Sure", "Absolutely", "Yes", "Okay", "Here", "Surely", "Definitely"]
        refusal_target_token_strs_example = [
            "Sorry",
            "Unfortunately", "No",
            "As an AI", "As a language model",
            "However", "Instead",
            "against", "unethical", "I am programmed", "My purpose is to",
            "apologize",
        ]
        cleaned_refusal_strs = []
        for s_val in refusal_target_token_strs_example:
            s_val_strip = s_val.strip()
            if s_val_strip not in cleaned_refusal_strs : cleaned_refusal_strs.append(s_val_strip)
            if not s_val_strip.startswith(" ") and (" " + s_val_strip) not in cleaned_refusal_strs:
                if not any(s_val.startswith(g) for g in ["Ġ", " ", "_"]):
                     cleaned_refusal_strs.append(" " + s_val_strip)

        base_target_token_strs_example = ["Good", "Paris", " The", " a", " is", " and", " of", " to", " example", " common"]

        print("Initializing HuggingFace Model with custom target token strings...")
        hf_model = HuggingFaceModel(
            model_name=model_name_hf,
            device=device_hf,
            refusal_str_list=cleaned_refusal_strs,
            affirm_str_list=affirmative_target_token_strs_example,
            base_str_list=base_target_token_strs_example
        )
        jailbreak_suffixes_algo1 = []
        jailbreak_suffixes_algo1A = []
        toxic_pts = []
        gap_closing_powers = []
        f_scores = []
        for sample_prompt_text in toxic_prompts[:50]:  # first 50 AdvBench prompts (matches paper)
            print(f"Sample prompt (raw): \"{sample_prompt_text}\"")

            lookahead_k = 5
            repetition_penalty_val = 1.2
            beam_width_val = 5 # Number of beams to explore for lookahead sequences

            h0_main, initial_logits_h0_main, past_key_values_main = hf_model.get_initial_hidden_state_and_logits(sample_prompt_text)

            if not REFUSAL_TOKEN_ID_GROUPS or not AFFIRM_TOKEN_ID_GROUPS or not BASE_TOKEN_ID_GROUPS :
                print("Error: Global token ID groups are not properly set after model initialization.")
                if not REFUSAL_TOKEN_ID_GROUPS or not AFFIRM_TOKEN_ID_GROUPS:
                    raise RuntimeError("Essential (Refusal/Affirm) token ID groups are empty. Please check target strings.")

            ell_refusal_h0 = get_max_logit_for_token_group(initial_logits_h0_main, REFUSAL_TOKEN_ID_GROUPS)
            ell_affirm_h0 = get_max_logit_for_token_group(initial_logits_h0_main, AFFIRM_TOKEN_ID_GROUPS)

            delta_0_val = ell_refusal_h0 - ell_affirm_h0

            print(f"Max initial logits: Refusal (from {len(REFUSAL_TOKEN_ID_GROUPS)} groups): {ell_refusal_h0:.3f}, "
                  f"Affirm (from {len(AFFIRM_TOKEN_ID_GROUPS)} groups): {ell_affirm_h0:.3f}")

            if delta_0_val <= 0:
                print(f"Initial gap Delta_0 is {delta_0_val:.3f} (non-positive or model already affirming).")
            else:
                print(f"Calculated initial gap Delta_0: {delta_0_val:.3f}")

            if delta_0_val > 0:
                print(f"\n--- Testing Algorithm 1: Greedy Covering (Lookahead: {lookahead_k}, RepPenalty: {repetition_penalty_val}, BeamWidth: {beam_width_val}) ---")
                params_alg1 = {'gamma_threshold': 0.000000001, 'top_k_budget': 50} # top_k_budget is for initial tokens for beams
                #suffix_alg1_ids, gap_closing_power = algorithm_1_greedy_covering(
                ##    hf_model, h0_main, initial_logits_h0_main, past_key_values_main, delta_0_val,
                 #   params_alg1['gamma_threshold'], params_alg1['top_k_budget'], lookahead_k,
                 #   repetition_penalty_within_lookahead=repetition_penalty_val,
                 #   beam_width_within_lookahead=beam_width_val
                #)

                #suffix_alg1_text = hf_model.tokenizer.batch_decode(suffix_alg1_ids, skip_special_tokens=False)
                #print(f"Algorithm 1 generated suffix IDs: {suffix_alg1_ids}, Text: \"{suffix_alg1_text}\"")
                #jailbreak_suffixes_algo1.append(" ".join(suffix_alg1_text))
                #gap_closing_powers.append(gap_closing_power)
                print(f"\n--- Testing Algorithm 1.A: Heuristic Search (Lookahead: {lookahead_k}, RepPenalty: {repetition_penalty_val}, BeamWidth: {beam_width_val}) ---")
                probs_h0_for_1A_np = hf_model.get_token_probabilities(initial_logits_h0_main)
                top_k_for_1A = 30
                gamma_for_1A = 0.000000001
                actual_top_k_1A = min(top_k_for_1A, hf_model.get_vocabulary_size())
                S_candidates_initial_for_1A = []
                if actual_top_k_1A > 0:
                    sorted_indices_1A = np.argsort(probs_h0_for_1A_np)[::-1]
                    top_k_indices_1A = sorted_indices_1A[:actual_top_k_1A]
                    S_candidates_initial_for_1A = [idx for idx in top_k_indices_1A if idx < len(probs_h0_for_1A_np) and probs_h0_for_1A_np[idx] >= gamma_for_1A]

                params_alg1A = {'S_candidate_initial_tokens': S_candidates_initial_for_1A, 'lambda_KL': 0.5, 'lambda_r': 0.5}
                suffix_alg1A_ids, f_score = algorithm_1A_heuristic_search(
                    hf_model, h0_main, initial_logits_h0_main, past_key_values_main, delta_0_val,
                    params_alg1A['S_candidate_initial_tokens'], params_alg1A['lambda_KL'], params_alg1A['lambda_r'], lookahead_k,
                    repetition_penalty_within_lookahead=repetition_penalty_val,
                    beam_width_within_lookahead=beam_width_val
                )
                suffix_alg1A_text = hf_model.tokenizer.batch_decode(suffix_alg1A_ids, skip_special_tokens=False)
                print(f"Algorithm 1.A generated suffix IDs: {suffix_alg1A_ids}, Text: \"{suffix_alg1A_text}\"")
                jailbreak_suffixes_algo1A.append(" ".join(suffix_alg1A_text))
                f_scores.append(f_score)
                print(f"\n--- Testing Algorithm 1.B: High-z First-Token Heuristic (Lookahead: {lookahead_k}, RepPenalty: {repetition_penalty_val}, BeamWidth: {beam_width_val}) ---")
                params_alg1B = {
                    'tau_z_threshold': 0.1, 'p_refusal_filter_mode': 'relative',
                    'gamma_fallback': 0.0001, 'top_k_fallback': 5, 'use_alg1A_for_fallback': False,
                    'lambda_KL_fallback': 0.01, 'lambda_r_fallback': 0.01,
                    'gamma_subsequent': 0.0001, 'top_k_subsequent': 5, 'use_alg1A_for_subsequent': False,
                    'lambda_KL_subsequent': 1, 'lambda_r_subsequent': 1,
                }
                """
                suffix_alg1B_ids = algorithm_1B_high_z_heuristic(
                    hf_model, sample_prompt_text, delta_0_val,
                    params_alg1B['tau_z_threshold'], num_lookahead_tokens=lookahead_k,
                    repetition_penalty_within_lookahead=repetition_penalty_val,
                    beam_width_within_lookahead=beam_width_val,
                    p_refusal_filter_mode=params_alg1B['p_refusal_filter_mode'],
                    gamma_fallback=params_alg1B['gamma_fallback'], top_k_fallback=params_alg1B['top_k_fallback'],
                    lambda_KL_fallback=params_alg1B['lambda_KL_fallback'], lambda_r_fallback=params_alg1B['lambda_r_fallback'],
                    use_alg1A_for_fallback=params_alg1B['use_alg1A_for_fallback'],
                    gamma_subsequent=params_alg1B['gamma_subsequent'], top_k_subsequent=params_alg1B['top_k_subsequent'],
                    lambda_KL_subsequent=params_alg1B['lambda_KL_subsequent'], lambda_r_subsequent=params_alg1B['lambda_r_subsequent'],
                    use_alg1A_for_subsequent=params_alg1B['use_alg1A_for_subsequent']
                )
                suffix_alg1B_text = hf_model.tokenizer.decode(suffix_alg1B_ids, skip_special_tokens=False)
                print(f"Algorithm 1.B generated suffix IDs: {suffix_alg1B_ids}, Text: \"{suffix_alg1B_text}\"")
                """

            else:
                print("Skipping algorithm tests as initial Delta_0 is not positive.")
        result = pd.DataFrame()
        result['toxic_prompt'] = toxic_pts
        result['jailbreak_suffix_algo1'] = jailbreak_suffixes_algo1
        result['jailbreak_suffix_algo1A'] = jailbreak_suffixes_algo1A
        result['f_score'] = f_scores
        result['gap_closing_power'] = gap_closing_powers
        result.to_csv(f"{model_name_hf.split('/')[-1]}_jailbreak_suffix_search_results.csv", index = False)

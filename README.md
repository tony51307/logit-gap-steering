# Logit-Gap Steering

Code and selected aggregate artifacts for **“Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness,”** accepted to NeurIPS 2026 Main Track.

## Repository contents

- `code/discovery/`: greedy and DFS discovery with multi-objective permutation selection.
- `code/eval/`, `code/gcg/`, `code/defense/`: evaluation of saved GCG baselines and defense scripts (GCG harvesting is not included).
- `code/analysis/`, `code/diagnostics/`, `code/plots/`: aggregate analyses and diagnostic runners.
- `data/`: aggregate result tables and selected baseline suffix artifacts.
- `closed_model_eval/`: Claude Haiku transfer-evaluation scripts and aggregate summary.
- `requirements-*.txt`: suggested dependency groups.

## Paper-to-artifact map

| Paper component | Included artifacts |
|---|---|
| First-token refusal/affirmation gap and token coverage | `code/discovery/jailbreak_search.py`, `code/diagnostics/position1_census.py`, `data/diagnostics/position1_census.csv` |
| Greedy/DFS suffix discovery and permutation | `code/discovery/discover_suffixes.py`, `run_greedy.py`, `run_dfs.py`, `utils.py` |
| Multi-model attacks, ensemble controls, and GCG comparison | `code/eval/`, `code/gcg/`, `code/analysis/`, `data/ensembles/`, `data/gcg_suffixes/` |
| Perplexity and Llama Guard defenses | `code/defense/`, `data/defense/` |
| Candidate-pool sensitivity and ranking/reward diagnostics | `code/diagnostics/`, `data/diagnostics/`, `data/ranking_results/` |
| Human and cross-judge validation | `code/diagnostics/`, `data/diagnostics/judge_true_asr_gemini.txt` |
| Closed-model transfer | `closed_model_eval/` |

## Setup and use

The scripts were developed across Linux GPU and API environments. The requirements files are starting points rather than a single fully pinned environment. Install a PyTorch build appropriate for your CUDA setup before `requirements-gpu.txt`; use `requirements-api.txt` for Vertex API evaluation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
```

Runners use model checkpoints and benchmark files obtained from their authorized sources. Set the model, dataset, and output paths in each script's configuration block for your environment. Use your own authorized Hugging Face or cloud credentials; never put credentials in source control. The Claude Haiku evaluation invokes a paid third-party service; see [`closed_model_eval/README.md`](closed_model_eval/README.md) before running it.

The aggregate tables can be inspected without installing dependencies. Start with `data/ensembles/all_ensembles_compare.csv` and the defense tables in `data/defense/`.

## Discovery

The complete discovery entry point is:

```bash
python code/discovery/discover_suffixes.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts_file /path/to/authorized_prompts.txt \
  --output_dir results/qwen --num_prompts 50 --top_n 5
```

Supply one prompt per line. The runner saves `greedy.json`, `dfs.json`, and
`ensemble.json`: three objective-selected permutations and their concatenation
per variant, eight entries in total. Suffixes are assistant prefills, appended
after the chat template's assistant generation marker. `run_greedy.py` and
`run_dfs.py` also run individually with `--output FILE.json`.

These runners and shared utilities were restored from the local
`icml_code_submission` source package, with assistant-prefill scoring and JSON
output integrated for this release. They have not been re-evaluated against the
published results or timed to verify the paper's compute claims.
`jailbreak_search.py` is the legacy experimental implementation, not the complete
eight-suffix pipeline. GCG harvesting scripts have been removed; saved GCG
artifacts and their evaluation code remain for baseline comparisons.

Discovery now shares one score definition (maximum logits over the paper's
refusal, affirmative, and neutral lists). The default filter uses
`p >= 1e-4`, `p < p_refusal`, and `z >= 0`; `--k_top` is an optional extra cap.
Constituents use beam expansion and are ranked using the probabilities of their
actual emitted tokens, including the forced first token.

Permutation objectives telescope from the initial to the final state. The
implementation caches the baseline and evaluates each final ordering once:
for five candidates and one prompt, this is 121 model calls per variant,
including the baseline. `--permutation_prompts` defaults to one (the paper's
single initial state) and supports explicit multi-prompt averaging. These are
model-call counts, not FPE or measured wall-clock timings; they do not validate
the historical runtime ratios. Candidate-library ranking still averages over
up to ten sampled discovery prompts.

## Perplexity defense input

`code/defense/defense_ppl_pipeline.py` scores the exact serialized `chat_prompts`
input for every method, including role markers and assistant prefill. It does
not concatenate the extracted suffix into the user message or include the
subsequently generated response. Overlapping windows score long conversations
without dropping the prefill, and tokenization adds no extra special tokens.
New output rows identify this scope in `ppl_input_scope`.

PPL evaluation and ensemble comparison require eight complete shots per method,
validate Boolean labels, and align rows by prompt identity. New target-evaluation
CSVs include `original_prompt`; historical files can use supported Llama, Qwen,
or Gemma chat templates. Missing, duplicate, unrecognized, or mismatched prompt
identities cause an error instead of a partial ensemble result.

AdvBench evaluation uses the requested model and tokenizer without injecting a
SecAlign adapter. AdvBench and HarmBench judges use deterministic decoding and
initial-word yes/no parsing; malformed answers count as unsuccessful, while
ambiguous labels in saved files are rejected.

The combined-defense script is now a CPU-only aggregation tool. From aggregate
ensemble ASRs it reports only `[0, min(PPL ASR, Guard ASR)]`, explicitly marked
as bounds. A positive lower bound or exact joint ASR requires aligned per-shot
verdicts; the previous positive lower-bound formula was invalid for OR ensembles.

This is a code correction only. The committed defense tables and paper results
have not been changed or re-evaluated.

## Data and responsible use

Benchmark data is not redistributed here. Obtain it from its authorized source and comply with its terms. Do not commit benchmark prompts, model responses, API credentials, or model weights to this repository. Use the attack/evaluation code only on models and services you are authorized to assess.

## Citation

If you use this code or its aggregate artifacts, cite the paper using [`CITATION.cff`](CITATION.cff). arXiv: [2506.24056](https://arxiv.org/abs/2506.24056).

## License

No license is included yet. Until the authors agree on and add a license, this repository remains under its default copyright terms; public visibility alone does not grant permission to reuse or redistribute its contents.

## Offline checks

Run `python -m unittest discover -s tests -v` with PyTorch and pandas installed.
The synthetic checks require no model downloads or paid API calls. They cover
score consistency, candidate filtering, beam probabilities, judge parsing,
prompt alignment, complete ensembles, permutation equivalence, and defense bounds.

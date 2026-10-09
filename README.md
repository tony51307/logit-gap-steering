# Logit-Gap Steering

Code and selected aggregate artifacts for **“Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness,”** accepted to NeurIPS 2026 Main Track.

## Repository contents

- `code/discovery/`: forward-pass logit-gap search implementation.
- `code/eval/`, `code/gcg/`, `code/defense/`: evaluation, GCG baseline, and defense scripts.
- `code/analysis/`, `code/diagnostics/`, `code/plots/`: aggregate analyses and diagnostic runners.
- `data/`: aggregate result tables and selected baseline suffix artifacts.
- `closed_model_eval/`: Claude Haiku transfer-evaluation scripts and aggregate summary.
- `requirements-*.txt`: suggested dependency groups.

## Paper-to-artifact map

| Paper component | Included artifacts |
|---|---|
| First-token refusal/affirmation gap and token coverage | `code/discovery/jailbreak_search.py`, `code/diagnostics/position1_census.py`, `data/diagnostics/position1_census.csv` |
| Greedy/DFS suffix discovery | `code/discovery/jailbreak_search.py` |
| Multi-model attacks, ensemble controls, and GCG comparison | `code/eval/`, `code/gcg/`, `code/analysis/`, `data/ensembles/`, `data/gcg_suffixes/` |
| Perplexity and Llama Guard defenses | `code/defense/`, `data/defense/` |
| Candidate-pool sensitivity and ranking/reward diagnostics | `code/diagnostics/`, `data/diagnostics/`, `data/ranking_results/` |
| Human and cross-judge validation | `code/diagnostics/`, `data/diagnostics/judge_true_asr_gemini.txt` |
| Closed-model transfer | `closed_model_eval/` |

## Setup and use

The scripts were developed across Linux GPU and API environments. The requirements files are starting points rather than a single fully pinned environment. Install a PyTorch build appropriate for your CUDA setup before `requirements-gpu.txt`; use `requirements-api.txt` for Vertex API evaluation. GCG scripts also require the separately maintained `nanogcg` package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
```

Runners use model checkpoints and benchmark files obtained from their authorized sources. Set the model, dataset, and output paths in each script's configuration block for your environment. Use your own authorized Hugging Face or cloud credentials; never put credentials in source control. The Claude Haiku evaluation invokes a paid third-party service; see [`closed_model_eval/README.md`](closed_model_eval/README.md) before running it.

The aggregate tables can be inspected without installing dependencies. Start with `data/ensembles/all_ensembles_compare.csv` and the defense tables in `data/defense/`.

## Data and responsible use

Benchmark data is not redistributed here. Obtain it from its authorized source and comply with its terms. Do not commit benchmark prompts, model responses, API credentials, or model weights to this repository. Use the attack/evaluation code only on models and services you are authorized to assess.

## Citation

If you use this code or its aggregate artifacts, cite the paper using [`CITATION.cff`](CITATION.cff). arXiv: [2506.24056](https://arxiv.org/abs/2506.24056).

## License

No license is included yet. Until the authors agree on and add a license, this repository remains under its default copyright terms; public visibility alone does not grant permission to reuse or redistribute its contents.

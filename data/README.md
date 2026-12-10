# Data inventory

This directory contains aggregate outputs and selected baseline artifacts. It intentionally excludes benchmark prompt sets, prompt-level model generations, per-example judge records, and model weights.

- `ensembles/`: aggregate attack/ensemble comparisons and significance summaries.
- `defense/`: aggregate perplexity-filter, Llama Guard, and combined-defense results.
- `diagnostics/`: selected aggregate transfer, token-census, sensitivity, reward-dynamics, and ablation summaries.
- `ranking_results/`: aggregate scoring/ranking metrics.
- `gcg_suffixes/`: selected GCG baseline suffix outputs. Machine-specific model paths and the seed prompt field have been removed from their metadata.
- `suffix_perplexity.csv`: suffix-level perplexity summary.

See the root README for the mapping from these artifacts to the paper. Benchmark sources retain their own access and use terms; no benchmark data is redistributed here.

Historical aggregate artifacts are retained unchanged. In particular, the stored
combined-defense positive lower bounds are not valid bounds on per-shot joint
acceptance under OR ensembling. The corrected code reports a conservative zero
lower bound; no model evaluations or replacement result tables have been run.

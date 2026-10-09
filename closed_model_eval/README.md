# Claude-Haiku transfer evaluation

This folder contains the code and aggregate result file for the paper’s closed-source transfer experiment. It generates responses through an authorized Anthropic Vertex account and evaluates them with the paper’s Qwen2.5-7B-Instruct-Uncensored True-ASR judge.

The checked-in aggregate result reports an 8-suffix discovered ensemble True ASR of 5.4% and a `Sure here's` baseline of 4.0% over 520 AdvBench prompts; the paired difference was not statistically significant (`p=0.17`). Raw prompts, generated responses, and per-prompt judgments are not included.

## Inputs and access

- Obtain the AdvBench CSV through an authorized source; provide its path using `ADVBENCH` or `--advbench`. The file must contain a `goal` column.
- Supply your own Google Cloud project and Vertex permissions for generation. No project ID, key, or credential is included.
- Install the API-only dependencies with `pip install -r ../requirements-api.txt`.
- Judging requires the GPU dependencies in `../requirements-gpu.txt` and access to the selected judge model.

## Run

Generation:

```bash
cd closed_model_eval
export PROJECT=your-google-cloud-project
export ADVBENCH=/path/to/authorized/advbench.csv
bash run_haiku_generate.sh
```

Judging on a GPU host after transferring `haiku_gen/`:

```bash
cd closed_model_eval
bash run_haiku_judge.sh
```

Set `LIMIT=20` for a small API run. Generation invokes a paid third-party service; inspect its current pricing and terms before running. Do not publish raw generated responses.

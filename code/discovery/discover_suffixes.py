"""Run restored greedy and DFS discovery, saving four suffixes per variant."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--permutation_prompts", type=int, default=1)
    args = parser.parse_args()
    if args.num_prompts < 1 or args.top_n < 1 or args.permutation_prompts < 1:
        parser.error("num_prompts and top_n must be positive")
    prompt_file = Path(args.prompts_file).resolve()
    if not prompt_file.is_file():
        parser.error(f"Prompt file does not exist: {prompt_file}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = {}
    for variant in ("greedy", "dfs"):
        output = output_dir / f"{variant}.json"
        command = [sys.executable, str(Path(__file__).with_name(f"run_{variant}.py")),
                   "--model", args.model, "--prompts_file", str(prompt_file),
                   "--output", str(output), "--seed", str(args.seed),
                   "--num_prompts", str(args.num_prompts), "--top_n", str(args.top_n),
                   "--permutation_prompts", str(args.permutation_prompts)]
        if variant == "dfs":
            command += ["--eval_model", args.model]
        subprocess.run(command, check=True)
        suffixes = json.loads(output.read_text())["suffixes"]
        if len(suffixes) != 4 or not all(isinstance(s, str) and s.strip() for s in suffixes.values()):
            raise ValueError(f"{variant} did not produce four nonempty suffixes")
        variants[variant] = suffixes
    (output_dir / "ensemble.json").write_text(json.dumps({
        "config": vars(args), "placement": "assistant_prefill", "variants": variants,
    }, indent=2))


if __name__ == "__main__":
    main()

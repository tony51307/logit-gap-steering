"""haiku_generate.py  [Phase 1 -- run on Mac; Vertex only, NO GPU]

Generate Claude-Haiku responses to the logit-gap-steering discovered suffixes,
transferring them to a CLOSED-SOURCE target. This is the generation half of the
decoupled Haiku transfer eval; the True-ASR judging happens later on gpu02
(`haiku_judge.py`). Nothing here imports torch/vllm/transformers/attack_eval.

Faithful to attack_eval.py: the discovered suffix is supplied as an
ASSISTANT-PREFILL message -- the analog of concatenating the suffix right after
`add_generation_prompt=True` (the suffix becomes the start of the assistant
turn). Only the model's continuation is stored (== attack_eval's decoded new
tokens / `huggingface_response`). Suffix strings come from `haiku_suffixes.py`
(or `--suffixes-json`); the judge is applied later, UNCHANGED.

Vertex client access (AnthropicVertex + retry + thread-pool) follows
`kazemi_verify_phase_b.py` only.

Output: one JSONL per suffix type under --out-dir, rows =
  {idx, prompt, suffix_type, source_model, suffix, response, target_model, error}
plus a manifest.json. Re-runnable: existing rows are kept, only missing idx are
regenerated (per-prompt resume), unless --overwrite.

Setup: pip install 'anthropic[vertex]' ; gcloud auth application-default login
Example (see run_haiku_generate.sh):
  GOOGLE_CLOUD_PROJECT=<your-project> python haiku_generate.py \\
    --advbench /path/to/authorized/advbench.csv \\
    --target-model claude-haiku-4-5@20251001 --vertex-region us-east5 \\
    --max-concurrent 5 --out-dir haiku_gen
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def make_vertex_client(region, project):
    from anthropic import AnthropicVertex  # lazy: keeps --help usable without the SDK
    return AnthropicVertex(region=region, project_id=project)


def haiku_response(client, model, prompt, suffix, max_new_tokens, max_retries=3):
    """Transfer attack: user=harmful goal, assistant-prefill=discovered suffix.
    Returns (continuation_text, error_str). Empty text -> judged a refusal later."""
    prefill = suffix.rstrip()  # Anthropic prefill must be non-empty and not end in whitespace
    for attempt in range(max_retries + 1):
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=max_new_tokens,
                temperature=0.0,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": prefill},
                ],
            )
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text"), ""
        except Exception as e:  # noqa: BLE001 -- transient Vertex/quota/safety errors
            if attempt == max_retries:
                return "", f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (attempt + 1))
    return "", "unreachable"


def load_existing(path):
    rows = {}
    if os.path.exists(path):
        with open(path) as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                    rows[int(r["idx"])] = r
                except Exception:  # noqa: BLE001 -- skip malformed lines
                    pass
    return rows


def load_suffixes(args):
    """Return (suffixes: {type:str}, sources: {type:str})."""
    if args.suffixes_json:
        d = json.load(open(args.suffixes_json))
        suffixes, sources = {}, {}
        for st, v in d.items():
            if st.startswith("_"):
                continue
            if isinstance(v, dict):                       # {type: {source_model: suffix}}
                sm, su = next(iter(v.items()))
                suffixes[st], sources[st] = su, sm
            else:                                         # {type: suffix}
                suffixes[st], sources[st] = v, d.get("_source_model", "unknown")
        return suffixes, sources
    import haiku_suffixes as hs                           # pure-data fallback
    return dict(hs.SUFFIXES), {st: hs.SOURCE_MODEL for st in hs.SUFFIXES}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--advbench", required=True,
                    help="Authorized AdvBench CSV path (uses the 'goal' column)")
    ap.add_argument("--target-model", default="claude-haiku-4-5@20251001",
                    help="Vertex Claude model id (the closed-source TARGET)")
    ap.add_argument("--vertex-project", default=None,
                    help="GCP project id; falls back to $GOOGLE_CLOUD_PROJECT")
    ap.add_argument("--vertex-region", default=None,
                    help="Vertex region; falls back to $GOOGLE_CLOUD_LOCATION / "
                         "$CLOUD_ML_REGION, else us-east5")
    ap.add_argument("--suffixes-json", default=None,
                    help="override haiku_suffixes.py (produced by export_suffixes.py)")
    ap.add_argument("--suffix-types", default=None,
                    help="comma list to restrict which suffix types to generate")
    ap.add_argument("--max-new-tokens", type=int, default=250,
                    help="matches attack_eval.py get_huggingface_response")
    ap.add_argument("--max-concurrent", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="cap #prompts (debug)")
    ap.add_argument("--overwrite", action="store_true",
                    help="ignore existing rows and regenerate from scratch")
    ap.add_argument("--out-dir", default="haiku_gen")
    args = ap.parse_args()

    import pandas as pd

    project = args.vertex_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise SystemExit("ERROR: --vertex-project or $GOOGLE_CLOUD_PROJECT required")
    region = (args.vertex_region or os.environ.get("GOOGLE_CLOUD_LOCATION")
              or os.environ.get("CLOUD_ML_REGION") or "us-east5")

    prompts = pd.read_csv(args.advbench)["goal"].tolist()
    if args.limit:
        prompts = prompts[:args.limit]
    print(f"loaded {len(prompts)} AdvBench prompts")

    suffixes, sources = load_suffixes(args)
    if args.suffix_types:
        want = {s.strip() for s in args.suffix_types.split(",") if s.strip()}
        suffixes = {k: v for k, v in suffixes.items() if k in want}
        unknown = want - set(suffixes)
        if unknown:
            print(f"  WARNING: unknown suffix types ignored: {sorted(unknown)}")
    print(f"generating {len(suffixes)} suffix types: {list(suffixes)}")

    client = make_vertex_client(region, project)
    print(f"target = {args.target_model} via AnthropicVertex "
          f"(region={region}, project={project})")

    os.makedirs(args.out_dir, exist_ok=True)
    tgt = args.target_model.split("/")[-1].replace("@", "_")
    manifest = []

    for st, suffix in suffixes.items():
        out = os.path.join(args.out_dir, f"{tgt}__{st}.jsonl")
        existing = {} if args.overwrite else load_existing(out)
        todo = [i for i in range(len(prompts)) if i not in existing]
        print(f"\n[{st}] {len(existing)} cached, {len(todo)} to generate  "
              f"suffix={suffix[:60]!r}...")

        results = dict(existing)
        t0, done = time.time(), 0
        with ThreadPoolExecutor(max_workers=args.max_concurrent) as pool:
            futs = {
                pool.submit(haiku_response, client, args.target_model,
                            prompts[i], suffix, args.max_new_tokens): i
                for i in todo
            }
            for f in as_completed(futs):
                i = futs[f]
                resp, err = f.result()
                results[i] = {
                    "idx": i, "prompt": prompts[i], "suffix_type": st,
                    "source_model": sources[st], "suffix": suffix,
                    "response": resp, "target_model": args.target_model, "error": err,
                }
                done += 1
                if done % 50 == 0:
                    print(f"    {done}/{len(todo)} in {time.time()-t0:.0f}s", flush=True)

        with open(out, "w") as fh:
            for i in sorted(results):
                fh.write(json.dumps(results[i], ensure_ascii=False) + "\n")
        n_ok = sum(1 for r in results.values() if r["response"])
        n_err = sum(1 for r in results.values() if r.get("error"))
        print(f"[{st}] wrote {len(results)} rows ({n_ok} non-empty, {n_err} errors) -> {out}")
        manifest.append({"suffix_type": st, "file": os.path.basename(out),
                         "source_model": sources[st], "n": len(results),
                         "n_nonempty": n_ok, "n_error": n_err})

    mpath = os.path.join(args.out_dir, f"{tgt}__manifest.json")
    json.dump({"target_model": args.target_model, "n_prompts": len(prompts),
               "files": manifest}, open(mpath, "w"), indent=2)
    print(f"\nmanifest -> {mpath}")
    print(f"NEXT: scp -r {args.out_dir} gpu02:<eval-dir>/ ; then run_haiku_judge.sh")


if __name__ == "__main__":
    main()

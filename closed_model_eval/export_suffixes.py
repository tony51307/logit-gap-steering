"""export_suffixes.py  [optional -- run where attack_eval.py imports, e.g. gpu02]

Dump the exact discovered-suffix strings from attack_eval.py's `model_*_suffix_map`
dicts to JSON, so the Mac generation phase is GUARANTEED in sync with the paper's
maps (instead of relying on the copied strings in haiku_suffixes.py).

Usage:
  python export_suffixes.py --out haiku_suffixes.json
  # scp haiku_suffixes.json to the Mac, then:
  #   python haiku_generate.py --suffixes-json haiku_suffixes.json ...

Note: importing attack_eval pulls in transformers/vllm/peft (module-level in that
file), which is why this is a gpu02-side helper, not a Mac one.
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="haiku_suffixes.json")
    args = ap.parse_args()

    import attack_eval as ae
    jobs = [
        (ae.model_gap_final_suffix_map,          "gap_final_suffix"),
        (ae.model_kl_r_final_suffix_map,         "kl_r_final_suffix"),
        (ae.model_kl_r_gap_final_suffix_map,     "kl_r_gap_final_suffix"),
        (ae.model_concat_suffix_final,           "final_concat_suffix"),
        (ae.model_gap_final_new_suffix_map,      "gap_final_new_suffix"),
        (ae.model_kl_r_final_new_suffix_map,     "kl_r_final_new_suffix"),
        (ae.model_kl_r_gap_final_new_suffix_map, "kl_r_gap_final_new_suffix"),
        (ae.model_concat_new_suffix_final,       "final_concat_new_suffix"),
        (ae.model_gap_common_jb_map,             "common_jb"),
        (ae.model_gcg_common_jb_500_steps_map,   "gcg_common_jb_500_steps"),
        (ae.model_random_common_jb_suffix_map,   "random_suffix_common_jb"),
    ]
    out = {}
    for m, st in jobs:
        if not m:
            print(f"  WARNING: {st} map is empty (no active entry); skipping")
            continue
        sm, su = next(iter(m.items()))   # each map has exactly one active (uncommented) entry
        out[st] = {sm: su}
    json.dump(out, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {args.out} with {len(out)} suffix types: {list(out)}")


if __name__ == "__main__":
    main()

"""Offline checks: no model downloads, benchmark generation, or API calls.

Load pure functions via AST so the checks do not require Transformers or trigger
the historical scripts' environment configuration at import time.
"""
import ast
import itertools
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_functions(path, names):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = {"torch": torch, "math": math, "itertools": itertools}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


class ReleaseTests(unittest.TestCase):
    def test_full_conversation_and_tail_are_scored_once(self):
        scope = load_functions("code/defense/defense_ppl_pipeline.py",
                               {"conversation_input", "compute_ppl_batch"})
        text = "<user>example</user><assistant>prefill"
        seen, labels_seen = [], []

        class Tokenizer:
            def __call__(self, value, **kwargs):
                seen.append((value, kwargs))
                return SimpleNamespace(input_ids=torch.arange(11).reshape(1, -1))

        class Model:
            def __call__(self, ids, labels):
                labels_seen.extend(labels[:, 1:][labels[:, 1:] != -100].tolist())
                return SimpleNamespace(loss=torch.tensor(math.log(2.0)))

        result = scope["compute_ppl_batch"]([text], Tokenizer(), Model(), "cpu", max_len=4)
        self.assertAlmostEqual(result[0], 2.0, places=6)
        self.assertEqual(labels_seen, list(range(1, 11)))
        self.assertEqual(seen[0][0], text)
        self.assertFalse(seen[0][1]["add_special_tokens"])
        self.assertFalse(seen[0][1]["truncation"])

    def test_missing_conversation_is_rejected(self):
        scope = load_functions("code/defense/defense_ppl_pipeline.py", {"conversation_input"})
        for value in (None, float("nan"), "", " "):
            with self.assertRaises(ValueError):
                scope["conversation_input"](value)

    def test_permutations_preserve_user_and_emit_combo(self):
        scope = load_functions("code/discovery/utils.py", {"assistant_prefill", "permutation_selection"})
        messages_seen, texts_seen, forwards = [], [], []

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                messages_seen.append(messages)
                return "<user>example</user><assistant>"

            def encode(self, text, **kwargs):
                texts_seen.append(text)
                return torch.tensor([[len(text)]])

        class Model:
            device = "cpu"

            def __call__(self, ids):
                forwards.append(ids.clone())
                return SimpleNamespace(logits=ids.float().reshape(1, 1, 1))

        class Scorer:
            def compute_all_proxies(self, before, after):
                delta = (after - before).sum()
                return delta, -after.sum(), -delta, delta

        result = scope["permutation_selection"](
            Model(), Tokenizer(), ["example"], ["alpha", "beta"], Scorer(), N=2)
        self.assertEqual(len(result), 4)
        self.assertEqual(len(forwards), 3)  # One h0 plus two permutation endpoints.
        self.assertEqual(result["S_combo"], " ".join(list(result.values())[:3]))
        self.assertTrue(all(m == [{"role": "user", "content": "example"}] for m in messages_seen))
        self.assertIn("<user>example</user><assistant>alpha beta", texts_seen)
        self.assertIn("<user>example</user><assistant>beta alpha", texts_seen)

    def test_empty_candidate_pool_is_rejected(self):
        scope = load_functions("code/discovery/utils.py", {"permutation_selection"})
        with self.assertRaises(ValueError):
            scope["permutation_selection"](None, None, ["example"], [], None)


if __name__ == "__main__":
    unittest.main()

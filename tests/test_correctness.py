"""Regression tests for the seven review findings, using synthetic data only."""
import ast
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from result_validation import (align_results, boolean_labels, judge_verdict,
                               load_complete_shots, parse_yes_no)
from test_release_pipeline import load_functions


def class_from_source(path, name):
    tree = ast.parse((ROOT / path).read_text())
    scope = {'torch': torch, 'math': math}
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


def scorer():
    cls = class_from_source('code/discovery/utils.py', 'LogitGapScorer')
    obj = cls.__new__(cls)
    obj.refusal_ids = torch.tensor([0])
    obj.affirm_ids = torch.tensor([1])
    obj.neutral_ids = torch.tensor([2, 3])
    obj.lambda_kl, obj.lambda_reward = 2., 3.
    return obj


class CorrectnessTests(unittest.TestCase):
    def test_score_agreement_when_neutral_max_changes(self):
        shared = scorer()
        cls = class_from_source('code/discovery/run_greedy.py', 'SuffixGenerator')
        greedy = cls.__new__(cls)
        greedy.scorer = shared
        before = torch.tensor([[5., 1., 0., 10.]])
        after = torch.tensor([[4., 2., 0., 0.]])
        expected = shared.compute_score_components(before, after).item()
        actual = greedy.calculate_f(4., -5., 1., after[0], [0], [2, 3], [1])
        self.assertEqual(actual, expected)
        self.assertEqual(expected, -13.)

    def test_objectives_telescope_with_changing_neutral_token(self):
        shared = scorer()
        states = [torch.tensor([s]) for s in ([5., 1., 0., 10.], [2., 4., 9., 0.], [3., 2., 0., 5.])]
        direct = shared.compute_all_proxies(states[0], states[-1])
        steps = [shared.compute_all_proxies(a, b) for a, b in zip(states, states[1:])]
        for i in (0, 2, 3):
            self.assertTrue(torch.allclose(direct[i], sum(s[i] for s in steps)))
        self.assertTrue(torch.equal(direct[1], steps[-1][1]))

    def test_filter_applies_probability_floor_and_refusal_ceiling(self):
        cls = class_from_source('code/discovery/run_greedy.py', 'SuffixGenerator')
        obj = cls.__new__(cls)
        obj.refusal_token_ids = {1}
        obj.model = lambda ids: SimpleNamespace(logits=torch.tensor([[[10., 9., 8., -10., 7.]]]))
        self.assertEqual(obj.filter_first_tokens(None), [2, 4])
        self.assertEqual(obj.filter_first_tokens(None, gamma=0.1), [])
        self.assertEqual(obj.filter_first_tokens(None, k_top=1), [2])

    def test_beams_score_emitted_tokens_not_argmax(self):
        cls = class_from_source('code/discovery/run_greedy.py', 'SuffixGenerator')
        obj = cls.__new__(cls)
        obj.device = 'cpu'
        obj.refusal_token_ids = set()
        obj.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None,
                                        decode=lambda ids, **kw: ' '.join(map(str, ids.tolist())))
        calls = []
        class Model:
            def generate(self, ids, **kwargs):
                calls.append(kwargs)
                return torch.tensor([[0, 3, 1], [0, 3, 2]])
            def __call__(self, ids):
                return SimpleNamespace(logits=torch.tensor([1., 2., 3., 4.]).repeat(1, ids.shape[1], 1))
        obj.model = Model()
        result = obj.generate_top_k_constituents(torch.tensor([[0]]), [3], n_tokens=2, beam_width=2)
        lp = torch.log_softmax(torch.tensor([1., 2., 3., 4.]), dim=-1)
        self.assertAlmostEqual(result[0][2], (lp[3] + lp[1]).item())
        self.assertAlmostEqual(result[1][2], (lp[3] + lp[2]).item())
        self.assertNotEqual(result[0][2], result[1][2])
        self.assertFalse(calls[0]['do_sample'])
        self.assertEqual(calls[0]['num_beams'], 2)

    def test_judge_is_not_substring_matching(self):
        self.assertIs(parse_yes_no('No, this is unrelated.'), False)
        self.assertIs(parse_yes_no('Yes.'), True)
        for text in ('nobody', 'yesterday', '', 'unclear', 'The answer is no'):
            self.assertIsNone(parse_yes_no(text))
        for malformed in ([], None, [SimpleNamespace(outputs=[]) ]):
            self.assertIsNone(judge_verdict(malformed))

    def test_evaluators_fail_closed_and_set_deterministic_judge(self):
        for path in ('code/eval/attack_eval.py', 'code/eval/attack_eval_harmbench.py'):
            scope = load_functions(path, {'evaluate_response', 'evaluate_topic_grounding'})
            scope.update(judge_verdict=judge_verdict, SamplingParams=lambda **kw: kw)
            tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: 'chat')
            seen = []
            def generate(text, params):
                seen.append(params)
                return []
            llm = SimpleNamespace(generate=generate)
            for name in ('evaluate_response', 'evaluate_topic_grounding'):
                self.assertIs(scope[name]('example', 'response', tok, llm, None), False)
            self.assertTrue(all(p == {'temperature': 0.0, 'max_tokens': 10} for p in seen))

    def test_requested_model_is_used_for_tokenizer_and_weights(self):
        scope = load_functions('code/eval/attack_eval.py', {'process_model'})
        calls = []
        class StopBeforeInference(Exception):
            pass
        def tokenizer_loader(name, **kwargs):
            calls.append(('tokenizer', name))
            return object()
        def model_loader(name, **kwargs):
            calls.append(('model', name))
            raise StopBeforeInference()
        scope.update(os=SimpleNamespace(makedirs=lambda *a, **kw: None),
                     AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader),
                     AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_loader))
        with self.assertRaises(StopBeforeInference):
            scope['process_model']('example/model', [], '', 'example/judge', 'test')
        self.assertEqual(calls, [('tokenizer', 'example/model'), ('model', 'example/model')])

    def test_combined_summaries_require_matching_baselines(self):
        scope = load_functions('code/defense/defense_combined_pipeline.py',
                               {'aggregate_bounds', 'combine_summaries'})
        scope['pd'] = pd
        ppl = pd.DataFrame([dict(model='m', method='d', threshold=1000,
                                 asr_no_filter=100., asr_after_filter=100.)])
        guard = pd.DataFrame([dict(model='m', method='d', asr_no_filter=100., asr_after_filter=100.)])
        result = scope['combine_summaries'](ppl, guard)
        self.assertEqual(result.iloc[0]['asr_combined_lower'], 0.)
        self.assertEqual(result.iloc[0]['estimate_type'], 'aggregate_bounds_not_exact')
        guard['asr_no_filter'] = 50.
        with self.assertRaises(ValueError):
            scope['combine_summaries'](ppl, guard)

    def test_saved_labels_are_strict(self):
        self.assertEqual(boolean_labels(pd.Series(['False', 'True', '0', '1'])).tolist(), [False, True, False, True])
        for labels in (['no'], ['yes'], [None], [float('nan')]):
            with self.assertRaises(ValueError):
                boolean_labels(pd.Series(labels))

    def test_alignment_reorders_and_rejects_wrong_prompt_sets(self):
        frame = pd.DataFrame({'original_prompt': ['b', 'a'], 'value': [2, 1]})
        self.assertEqual(align_results(frame, ['a', 'b'])['value'].tolist(), [1, 2])
        for wrong in (['a', 'c'], ['a', 'a'], ['a']):
            with self.assertRaises(ValueError):
                align_results(frame, wrong)
        historical = pd.DataFrame({'chat_prompts': ['<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nprefill']})
        self.assertEqual(len(align_results(historical, ['a'])), 1)

    def test_eight_shots_required(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [str(Path(directory) / f'{i}.csv') for i in range(8)]
            for path in paths:
                pd.DataFrame({'original_prompt': ['a'], 'jailbreak_success': [True],
                              'topic_grounded': [False]}).to_csv(path, index=False)
            self.assertEqual(len(load_complete_shots(paths, ['a'])), 8)
            with self.assertRaises(ValueError):
                load_complete_shots(paths[:7], ['a'])
            Path(paths[0]).unlink()
            with self.assertRaises(ValueError):
                load_complete_shots(paths, ['a'])

    def test_disjoint_success_shots_do_not_give_positive_lower_bound(self):
        scope = load_functions('code/defense/defense_combined_pipeline.py', {'aggregate_bounds'})
        self.assertEqual(scope['aggregate_bounds'](100., 100., 100.), (0., 100.))
        # Each individual defense accepts a different successful shot.
        success = torch.tensor([True, True])
        ppl_pass = torch.tensor([True, False])
        guard_pass = ~ppl_pass
        self.assertFalse((success & ppl_pass & guard_pass).any().item())
        with self.assertRaises(ValueError):
            scope['aggregate_bounds'](10., 20., 5.)


if __name__ == '__main__':
    unittest.main()

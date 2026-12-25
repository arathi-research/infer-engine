#!/usr/bin/env python3
"""Check nullable OpenAI tool fragments without relaxing completed-call safety."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import unittest

SCRIPT = Path(__file__).with_name('eval-quality.py')
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('quality_stream_under_test', SCRIPT)
EVALUATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = EVALUATOR
SPEC.loader.exec_module(EVALUATOR)


class StreamContract(unittest.TestCase):
    def setUp(self):
        self.fragments = [
            {'index': 0, 'id': 'call_alpha', 'type': 'function',
             'function': {'name': 'lookup_constant', 'arguments': None}},
            {'index': 0, 'id': None, 'type': None,
             'function': {'name': None, 'arguments': '{'}},
            {'index': 0, 'id': None, 'type': 'function',
             'function': {'name': None, 'arguments': '"name":"alpha"}'}}]

    def parse(self, fragments, done=True):
        chunks = [{'model': 'fixture', 'choices': [{'index': 0, 'delta': {'tool_calls': [item]},
                    'finish_reason': None}]} for item in fragments]
        chunks.append({'model': 'fixture', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}],
                       'usage': {'prompt_tokens': 10, 'completion_tokens': 12}})
        wire = ''.join('data: ' + json.dumps(item) + '\n\n' for item in chunks)
        if done:
            wire += 'data: [DONE]\n\n'
        return EVALUATOR.parse_sse(io.BytesIO(wire.encode()), time.monotonic(), {}, expected_model='fixture')

    def test_nullable_fragments_assemble_one_complete_call(self):
        response = self.parse(self.fragments)
        self.assertEqual(response['finish_reason'], 'tool_calls')
        self.assertEqual(response['tool_calls'], [{'id': 'call_alpha', 'type': 'function',
            'function': {'name': 'lookup_constant', 'arguments': '{"name":"alpha"}'}}])

    def test_nontext_fragments_and_unknown_types_remain_errors(self):
        for field, invalid in (('name', 7), ('arguments', []), ('type', 'custom')):
            with self.subTest(field=field):
                fragments = copy.deepcopy(self.fragments)
                target = fragments[1] if field == 'type' else fragments[1]['function']
                target[field] = invalid
                with self.assertRaises(EVALUATOR.EvaluationError):
                    self.parse(fragments)

    def test_null_does_not_supply_a_missing_required_name(self):
        self.fragments[0]['function']['name'] = None
        with self.assertRaises(EVALUATOR.EvaluationError):
            self.parse(self.fragments)

    def test_incomplete_arguments_remain_errors(self):
        self.fragments[-1]['function']['arguments'] = '"name":'
        with self.assertRaises((EVALUATOR.EvaluationError, ValueError)):
            self.parse(self.fragments)

    def test_complete_call_without_stream_termination_remains_error(self):
        with self.assertRaises(EVALUATOR.EvaluationError):
            self.parse(self.fragments, done=False)


if __name__ == '__main__':
    unittest.main()

import copy
import json
import os
import unittest

import native_canary_inputs as inputs
import native_canary_projects as projects
import native_inputs
import native_long_inputs as retention
import native_prefill_plan


class ProjectCanaryTests(unittest.TestCase):
    def test_bad_inventory_fails_closed(self):
        self.assertEqual(projects.check([], [], None)['difference']['field'], 'rows')
        with self.assertRaises(ValueError):
            projects.exercise([], None)

    @unittest.skipUnless(os.environ.get('NATIVE_RETENTION_TEST_PLAN'), 'real long-context plan not supplied')
    def test_long_json_and_child_frames_preserve_every_pinned_prompt_id(self):
        with open(os.environ['NATIVE_RETENTION_TEST_PLAN'], encoding='utf-8') as stream:
            plan = json.load(stream)
        reference = native_prefill_plan.reference(plan)
        diagnostic = plan['diagnostic']
        retention.check_plan(diagnostic, reference)
        module, chat = inputs.adapter(plan['argv'][1])
        for i, size in zip(retention.LONG_ROWS, retention.TARGETS, strict=True):
            row = diagnostic['requests']['A'][i]
            expected = diagnostic['specs']['A1']['requests'][i]
            request = dict(model='native-canary', messages=[dict(role='user', content=row['prompt'])],
                           temperature=0, seed=189, chat_template_kwargs=dict(enable_thinking=False),
                           cache_prompt=False, reasoning_effort='off', max_tokens=row['max_tokens'])
            encoded = module._json(request)
            self.assertLessEqual(len(encoded), module.MAX_BODY)
            ids, limit, _, _ = chat.prepare(module.strict_json(encoded.decode('utf-8')))
            self.assertEqual(len(ids), size)
            payload = module._json(dict(ids=ids, max_tokens=limit)) + b'\n'
            self.assertLessEqual(len(payload), module.MAX_BODY)
            wire = module.strict_json(payload)
            self.assertTrue(wire['ids'] == expected['prompt_ids'])
            self.assertEqual(wire['max_tokens'], expected['max_tokens'])

    @unittest.skipUnless(os.environ.get('NATIVE_PROJECT_TEST_PLAN'), 'real tokenizer plan not supplied')
    def test_real_token_identity_and_client_validation(self):
        with open(os.environ['NATIVE_PROJECT_TEST_PLAN'], encoding='utf-8') as stream:
            reference = native_prefill_plan.reference(json.load(stream))
        rows = projects.requests(reference)
        self.assertEqual(len(rows), 13)
        self.assertEqual(rows[6]['max_tokens'], 24)
        self.assertTrue(all(row['max_tokens'] == 512 for row in rows[:6] + rows[7:]))
        records = []
        for i, row in enumerate(rows):
            text = native_inputs._ANSWER if i == 6 else 'x'
            ids = reference.raw(text)
            _, prompt = reference.render({'prompt': row['messages'][0]['content'],
                                          'max_tokens': row['max_tokens']})
            usage = {'prompt_tokens': len(prompt), 'completion_tokens': len(ids),
                     'total_tokens': len(prompt) + len(ids)}
            records.append({'status': 200, 'data': {'id': 'chatcmpl-' + format(i, '032x'),
                'object': 'chat.completion', 'created': 1, 'model': 'native-canary',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                             'finish_reason': 'stop'}], 'usage': usage},
                'trace': {'prompt_ids': prompt, 'max_tokens': row['max_tokens'], 'ids': ids,
                          'finish': 'stop', 'stop_id': 248046}})
        result = projects.check(rows, records, reference)
        self.assertEqual(result['difference'], {'request': 0, 'field': 'answer_ids'})
        self.assertEqual(result['metrics']['checked'], 13)
        self.assertEqual(result['metrics']['changed'], [*range(6), *range(7, 13)])
        changed = copy.deepcopy(records)
        reset = changed[6]
        reset['data']['choices'][0]['message']['content'] = 'x'
        reset['trace']['ids'] = reference.raw('x')
        usage = reset['data']['usage']
        usage['completion_tokens'] = len(reset['trace']['ids'])
        usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
        self.assertEqual(projects.check(rows, changed, reference)['difference'],
                         {'request': 6, 'field': 'reset_answer'})
        changed = copy.deepcopy(records)
        changed[3]['data']['choices'][0]['message']['content'] += 'x'
        self.assertEqual(projects.check(rows, changed, reference)['difference'],
                         {'request': 3, 'field': 'client_text'})
        changed = copy.deepcopy(records)
        changed[2]['data']['usage']['completion_tokens'] = True
        self.assertEqual(projects.check(rows, changed, reference)['difference'],
                         {'request': 2, 'field': 'usage'})


if __name__ == '__main__':
    unittest.main()

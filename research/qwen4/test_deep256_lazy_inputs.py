"""Portable writer identity and privacy edges, with one token per character."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign as campaign
import deep256_campaign_prefix as prefix
import deep256_lazy_inputs as inputs
import deep256_panel as p
import deep256_prefix_repairs as workload


class Fixtures(p.Fixtures):
    def __init__(self):
        self.counts = {}
        self.frontend = SimpleNamespace(openai_to_messages=lambda body: (body['messages'], None, {}))
        self.template = SimpleNamespace(render=lambda messages, **kw: ''.join(m['content'] for m in messages))
        self.tok = SimpleNamespace(encode=lambda text, **kw: list(map(ord, text)))


def pin(fixtures, body, ids):
    spec = body['strata_prefix']
    messages = body['messages']
    if 'messages' in spec:
        return len(fixtures.template.render(messages[:spec['messages']]))
    return len(fixtures.template.render(messages[:spec['message']])) + spec['chars']


def evidence(fixtures, roster):
    manifest = campaign.manifest(fixtures)
    direct, full = {}, {}
    for arm in ('A1', 'A2'):
        direct[arm] = dict(cases=[dict(name=b['name'], n=b['n'], request=b['request'], prompt=b['render'])
                                  for b in manifest[1:-2]])
        full[arm] = {}
        for group, tasks in (('repairs', roster[:16]), ('transfer', roster[16:])):
            history = workload._history(tasks)
            rows = []
            for task in tasks:
                key, n = fixtures.measure(workload._body(history, task.prompt, 768))
                rows.append(dict(name=task.name, calls=[dict(role='writer', prompt=key, n=n, cap=768)]))
            full[arm][group] = dict(rows=rows)
    return dict(direct=direct, full=full, direct_plan=dict(cases=manifest, fixtures='new'),
                prefix_plan=dict(tail_chars=512, fixtures='old'))


class WriterInputs(unittest.TestCase):
    def setUp(self):
        self.tasks = tuple(SimpleNamespace(name=f'case{i}', prompt=(
            f'Preserve this contract for case {i}.\n\nBroken function:\n```python\ndef f{i}(): return 0\n```\n'
            'Private submission instructions.')) for i in range(22))
        fixtures = Fixtures()
        for owner, name, value in ((p, 'fixtures', lambda: fixtures), (campaign, 'tasks', lambda: self.tasks),
                                   (prefix, '_pin_tokens', pin)):
            replacement = patch.object(owner, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.bundle = evidence(fixtures, self.tasks)

    def test_packaging_drift_does_not_expose_common_private_text(self):
        result = inputs.render(self.bundle)
        for group, tasks in (('repairs', self.tasks[:16]), ('transfer', self.tasks[16:])):
            public = sum(len(m['content']) for m in workload._history(tasks)[:2])
            self.assertEqual(result[group]['public_tokens'], public)
            self.assertEqual(result[group]['legacy_pin_tokens'], public - 512)
            self.assertTrue(all(type(value) is int for value in result[group].values()))

    def test_one_late_writer_on_either_arm_cannot_drift(self):
        for arm in ('A1', 'A2'):
            case = self.bundle['direct'][arm]['cases'][-1]
            row = self.bundle['full'][arm]['transfer']['rows'][-1]
            writer = row['calls'][0]
            for record, field in ((case, 'request'), (case, 'n'), (case, 'prompt'), (row, 'name'),
                                  (writer, 'n'), (writer, 'cap'), (writer, 'prompt')):
                with self.subTest(arm=arm, field=field), patch.dict(record, {field: 0}), self.assertRaises(p.Invalid):
                    inputs.render(self.bundle)

    def test_missing_fence_cannot_make_submission_instructions_public(self):
        task = self.tasks[-1]
        task.prompt = task.prompt.replace('\n```\n', '\n')
        with self.assertRaises(p.Invalid):
            inputs._requests(workload._history(self.tasks[16:]), task)

    def test_even_an_identical_assistant_turn_is_not_shareable(self):
        def overrun(fixtures, body, ids):
            return pin(fixtures, body, ids) + 1

        with patch.object(prefix, '_pin_tokens', overrun), self.assertRaises(p.Invalid):
            inputs.render(self.bundle)


if __name__ == '__main__':
    unittest.main()

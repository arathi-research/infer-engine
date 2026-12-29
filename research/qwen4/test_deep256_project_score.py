"""Portable receipt and paired-comparison checks for the project window."""
import copy
import json
import unittest

import deep256_campaign as campaign
from deep256_panel import Invalid, digest
import deep256_project_panel as panel
import deep256_project_score as score


class Fixtures:
    def measure(self, body):
        text = json.dumps(body, sort_keys=True)
        return digest(['render', body]), len(text) + 1


def receipt(name, binding, *, tool=False):
    n = binding['n']
    native = dict(prompt_n=n, predicted_n=1, cache_n=0, prompt_ms=1, predicted_ms=1)
    if name not in ('warm', 'tool'):
        native.update(draft_n=1, draft_n_accepted=0)
    return dict(name=name, prompt=binding['render'], request=binding['request'], answer=digest(['answer', name]),
                finish='tool_calls' if tool else 'stop', n=n, out=1, cached=0, native=native,
                thought=0, queue_s=0, ttft_s=.01, visible_ttft_s=None if tool else .01, reply_s=.02)


def fixture():
    fixtures = Fixtures()
    bindings = panel.manifest(fixtures)
    cases = campaign.manifest(fixtures)
    arms = {}
    for label in panel.ORDER:
        rows = [receipt('warm', cases[0])]
        entries = {(d, e['name']): e for d in panel.DOMAINS for e in bindings[d]}
        for domain, name, role in panel.schedule(label, bindings):
            row = receipt(name, entries[domain, name][role])
            holdout = (None if domain == 'regression' and
                       campaign.checks(next(t for t in campaign.tasks() if t.name == name)) == 1 else True)
            row.update(domain=domain, role=role, prior=None, reason='', primary=True,
                       holdout=holdout, verified=True, verdict_s=.03)
            rows.append(row)
        rows.append(receipt('tool', cases[23], tool=True))
        arms[label] = dict(label=label, rows=rows, wall_s=.03 * (len(rows)-2) + 1)
    return arms, bindings, cases


def outcome(primary, hidden, n=10, seconds=1):
    return dict(primary=primary, holdout=hidden, verified=primary and hidden is not False,
                n=n, out=1, verdict_s=seconds, answer=digest([primary, hidden, n]))


class ProjectScoreTests(unittest.TestCase):
    def test_real_receipts_and_identical_local_are_counted_once(self):
        arms, bindings, cases = fixture()
        groups, physical = score.read(arms, bindings, cases)
        for label in panel.ORDER:
            self.assertEqual(physical[label]['calls'], len(arms[label]['rows'])-2)
            for domain in ('library', 'telemetry'):
                for entry in bindings[domain]:
                    task = groups[label][domain][entry['name']]
                    if entry['selected'] == entry['local']:
                        self.assertIs(task['selected'], task['local'])
        result = score.score(arms, bindings, cases, timing=False)
        self.assertFalse(result['passed'])
        self.assertTrue(result['control_match'])
        self.assertNotIn('wall_s', result['physical']['S1'])
        self.assertNotIn('verdict_s', result['domains']['library']['arms']['S1']['selected'])
        self.assertNotIn('prompt_saving', result['domains']['library']['comparisons']['S1']['S1'])

    def test_receipt_mutations_and_reordering_are_rejected(self):
        arms, bindings, cases = fixture()
        for mutate in ('request', 'prompt', 'native', 'extra', 'order', 'prior', 'verdict'):
            broken = copy.deepcopy(arms)
            row = broken['S1']['rows'][1]
            if mutate in ('request', 'prompt'):
                row[mutate] = 'f' * 64
            elif mutate == 'native':
                row['native']['prompt_n'] += 1
            elif mutate == 'extra':
                broken['S1']['rows'].insert(1, copy.deepcopy(row))
            elif mutate == 'order':
                broken['S1']['rows'][1:3] = reversed(broken['S1']['rows'][1:3])
            elif mutate == 'prior':
                row['prior'] = 'f' * 64
            else:
                row['verified'] = False
            with self.subTest(mutate=mutate), self.assertRaises(Invalid):
                score.read(broken, bindings, cases)

    def test_frozen_inputs_and_bookends_are_bound(self):
        arms, bindings, cases = fixture()
        broken = copy.deepcopy(bindings)
        broken['library'][0]['selected']['render'] = 'f' * 64
        with self.assertRaises(Invalid):
            score.read(arms, broken, cases)
        arms['S2']['rows'][0]['answer'] = digest('different warm')
        self.assertFalse(score.score(arms, bindings, cases, timing=True)['control_match'])

    def test_retry_receipt_requires_its_own_public_parent(self):
        arms, bindings, cases = fixture()
        rows = arms['S1']['rows']
        index = next(i for i, row in enumerate(rows)
                     if row.get('domain') == 'library' and row.get('role') == 'selected')
        first = rows[index]
        reason = next(r for r in score.hard._reasons('library')
                      if r != 'Return just one python fenced code block.')
        first.update(primary=False, holdout=False, verified=False, reason=reason)
        body = panel.body('library', first['name'], 'selected_retry', 'synthetic answer', reason)
        render, n = Fixtures().measure(body)
        binding = dict(request=digest(body), render=render, n=n, cap=campaign.CAP)
        retry = receipt(first['name'], binding)
        retry.update(domain='library', role='selected_retry', prior=first['answer'], reason='',
                     primary=True, holdout=True, verified=True, verdict_s=.03)
        rows.insert(index + 1, retry)
        arms['S1']['wall_s'] += .03
        groups, _ = score.read(arms, bindings, cases)
        self.assertEqual(score.calls(groups['S1']['library'][first['name']], 'selected'), (first, retry))
        for field, value in (('prior', digest('wrong parent')), ('role', 'full_retry')):
            broken = copy.deepcopy(arms)
            broken['S1']['rows'][index + 1][field] = value
            with self.subTest(field=field), self.assertRaises(Invalid):
                score.read(broken, bindings, cases)

    def test_own_feedback_only_and_hidden_failure_never_retries(self):
        full = outcome(False, False, 100)
        full_retry = outcome(True, True, 110)
        selected = outcome(True, False, 20)
        task = dict(full=full, full_retry=full_retry, selected=selected, local=selected)
        self.assertEqual(score.calls(task, 'full'), (full, full_retry))
        self.assertEqual(score.calls(task, 'selected'), (selected,))
        self.assertEqual(score.calls(task, 'local'), (selected,))
        summary, _ = score._policy({'a': task}, 'full', True)
        self.assertEqual((summary['calls'], summary['prompt'], summary['verified']), (2, 210, 1))

    def test_identity_gates_and_exact_thresholds(self):
        good = outcome(True, True)
        hidden = outcome(True, False)
        bad = outcome(False, False)
        control = ({'prompt': 400, 'verified': 1, 'verdict_s': 11}, {'a': good, 'b': bad})
        trial = ({'prompt': 300, 'verified': 1, 'verdict_s': 10}, {'a': good, 'b': bad})
        self.assertTrue(score._contrast(control, trial, True)['passed'])
        trial[1]['a'], trial[1]['b'] = bad, good
        self.assertFalse(score._contrast(control, trial, True)['gates']['no_verified_loss'])
        trial[1]['a'], trial[1]['b'] = good, hidden
        self.assertFalse(score._contrast(control, trial, True)['gates']['no_additional_hidden_only'])
        with self.assertRaises(Invalid):
            score._contrast(control, (trial[0], {'a': good, 'c': bad}), True)
        self.assertNotIn('rate_gain', score._contrast(control, trial, False))


if __name__ == '__main__':
    unittest.main()

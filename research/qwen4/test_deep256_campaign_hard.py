import unittest

import deep256_campaign as campaign
import deep256_campaign_hard as hard
import deep256_hard_panel as panel
import deep256_hard_score as score
from deep256_panel import Invalid, digest
import deep256_repairs as repairs


class Render:
    def measure(self, body):
        return digest(['render', body]), 100*len(body['messages'])


def _row(binding, name):
    n = binding['n']
    return dict(name=name, request=binding['request'], prompt=binding['render'], answer=digest(name),
                finish='tool_calls' if name == 'tool' else 'stop', n=n, out=8, cached=0, thought=0,
                queue_s=0, ttft_s=.01, visible_ttft_s=None if name == 'tool' else .02, reply_s=.2,
                native=dict(prompt_n=n, cache_n=0, predicted_n=8, prompt_ms=2, predicted_ms=100,
                            draft_n=7, draft_n_accepted=4))


def _arm(label, bindings, cases):
    roster = {r['name']: r for records in bindings.values() for r in records}
    rows = [_row(cases[0], 'warm')]
    for domain, name, role in panel.schedule(label, bindings):
        entry = roster[name]
        short = role == 'short'
        miss = short and entry in bindings[domain][:2] and domain != 'regression'
        first = _row(entry[role], name)
        first.update(domain=domain, role=role, prior=None, reason=repairs.MISMATCH if miss else '',
                     primary=not miss, holdout=True, verified=not miss, verdict_s=.3 if short else 2.,
                     probe=None if domain == 'regression' else not miss)
        rows.append(first)
        if miss:
            again = _row(entry['full'], name)
            again.update(domain=domain, role='fresh_full', prior=None, reason='', primary=True,
                         holdout=True, verified=True, verdict_s=2., probe=None)
            rows.append(again)
    rows.append(_row(cases[23], 'tool'))
    return dict(label=label, rows=rows, wall_s=45.)


class HardPanel(unittest.TestCase):
    def setUp(self):
        self.bindings = panel.manifest(Render(), hard.regression())
        self.cases = campaign.manifest(Render())
        self.plan = dict(cases=self.cases, spec=dict(bindings=self.bindings))
        self.arms = {label: _arm(label, self.bindings, self.cases) for label in panel.ORDER}
        self.audits = {label: dict(native=dict(expert_slots=9400)) for label in panel.ORDER}

    def test_scored_order_and_non_timing_diagnostic(self):
        result = hard.evaluate(self.arms, self.audits, self.plan, clean=True)
        self.assertTrue(result['passed'])
        self.assertTrue(result['policy_passed']['insured'])
        self.assertEqual(result['domains']['settlement']['arms']['S2']['insured']['calls'], 8)
        self.assertEqual(result['physical']['S1']['calls'], 30)
        result = hard.evaluate(self.arms, self.audits, self.plan, clean=False)
        self.assertFalse(result['timing'])
        self.assertFalse(result['passed'])
        self.assertNotIn('verdict_s', result['physical']['S1'])
        self.assertNotIn('verified_per_hour', result['domains']['dispatch']['arms']['S1']['fresh'])
        self.audits['S2']['native']['expert_slots'] -= 1
        self.assertFalse(hard.evaluate(self.arms, self.audits, self.plan, clean=True)['timing'])

    def test_wrong_regression_and_unscheduled_extra_call(self):
        self.arms['S1']['rows'].insert(-1, None)
        with self.assertRaises(Invalid):
            score.read(self.arms, self.bindings, self.cases)
        other = next(task.name for task in campaign.tasks() if task.name != hard.regression())
        with self.assertRaises(Invalid):
            hard.recipe({'extra_env': {}}, 'a'*64, panel.manifest(Render(), other))

    def test_rejects_an_independent_failure_as_retry_trigger(self):
        first = next(r for r in self.arms['S2']['rows'] if r.get('role') == 'short' and not r['primary'])
        first.update(primary=True, holdout=False, reason='')
        with self.assertRaises(Invalid):
            score.read(self.arms, self.bindings, self.cases)

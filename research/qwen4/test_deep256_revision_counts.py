"""Synthetic, fully collected revision panels; no service or sandbox."""
import unittest

from deep256_panel import Invalid, digest
import deep256_repair_power as power
from deep256_repairs import MISMATCH
from deep256_revision_counts import diagnostics
from test_deep256_revision_panel import synthetic_arm


class RevisionCounts(unittest.TestCase):
    def setUp(self):
        groups = power.suites()
        full, short, left, right = [r.primary.task.name for r in groups['fulfillment'][:4]]
        meter = groups['metering'][0].primary.task.name
        self.arms = {}
        for label, hidden in (('S1', left), ('S2', right)):
            verdicts = {(full, 'full'): (MISMATCH, True), (short, 'short'): (MISMATCH, False),
                        (short, 'fresh_full'): ('', False), (short, 'feedback_short'): (MISMATCH, True),
                        (hidden, 'full'): ('', False), (hidden, 'short'): ('', False),
                        (meter, 'short' if label == 'S1' else 'full'): ('', False)}
            self.arms[label], self.bindings, self.cases = synthetic_arm(label, verdicts)

    def result(self):
        return diagnostics(self.arms, self.bindings, self.cases)

    def test_primary_only_routing_charges_failed_and_hidden_rejected_attempts(self):
        arm = self.result()['domains']['fulfillment']['arms']['S1']
        rows = [r for r in self.arms['S1']['rows'] if r.get('domain') == 'fulfillment']
        for policy, first, primary, verified in (('eager_retry', 'full', 6, 5), ('fresh_full', 'short', 6, 4),
                                                 ('feedback_full', 'short', 6, 5), ('feedback_short', 'short', 5, 4)):
            charged = [r for r in rows if r['role'] in (first, policy)]
            self.assertEqual({k: v for k, v in arm[policy].items() if k != 'against'},
                             dict(calls=7, prompt=sum(r['n'] for r in charged), output=sum(r['out'] for r in charged),
                                  first_verified=4, retries=1, retry_verified=verified-4,
                                  final_primary=primary, final_verified=verified))

    def test_equal_totals_do_not_hide_losses_and_drift_has_direction(self):
        domains = self.result()['domains']
        fulfillment = domains['fulfillment']
        against = fulfillment['arms']['S1']['feedback_full']['against']
        self.assertEqual(against, dict(S1=dict(lost=0, gained=0), S2=dict(lost=1, gained=1)))
        self.assertEqual(fulfillment['drift']['feedback_full'], dict(lost=1, gained=1))
        meter = domains['metering']
        self.assertEqual(meter['drift']['eager_retry'], dict(lost=1, gained=0))
        self.assertEqual(meter['drift']['feedback_short'], dict(lost=0, gained=1))
        for policy in ('fresh_full', 'feedback_full', 'feedback_short'):
            item = meter['arms']['S1'][policy]
            self.assertEqual((item['calls'], item['retries'], item['final_verified']), (6, 0, 5))
            self.assertEqual(item['against']['S1'], dict(lost=1, gained=0))

    def test_counts_only_and_bracket_budget_still_enforced(self):
        result = self.result()
        self.assertEqual(set(result), {'domains'})
        for domain in result['domains'].values():
            self.assertEqual(set(domain), {'arms', 'drift'})
        self.arms['S1']['wall_s'] = 350
        self.assertEqual(self.result(), result)
        self.arms['S2']['wall_s'] = 350
        with self.assertRaises(Invalid):
            self.result()

    def test_joint_feedback_link_and_arm_labels_are_required(self):
        self.arms['S1'], self.arms['S2'] = self.arms['S2'], self.arms['S1']
        with self.assertRaises(Invalid):
            self.result()
        self.arms['S1'], self.arms['S2'] = self.arms['S2'], self.arms['S1']
        retry = next(r for r in self.arms['S2']['rows'] if r.get('role') == 'feedback_full')
        retry['prompt'] = digest('different render for identical feedback')
        with self.assertRaises(Invalid):
            self.result()


if __name__ == '__main__':
    unittest.main()

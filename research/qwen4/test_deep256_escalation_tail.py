"""Portable numerical checks for escalation tail accounting."""
import unittest

import deep256_escalation_tail as tail
from deep256_panel import Invalid


def row(role, primary=True, holdout=True, n=10, out=2, seconds=1):
    return {'role': role, 'primary': primary, 'holdout': holdout,
            'verified': primary and holdout, 'n': n, 'out': out, 'verdict_s': seconds}


def groups():
    return {start: {domain: {
        str(i): {'full': row('full', n=100), 'short': row('short', n=10)}
        for i in (range(10) if start == 'S1' else reversed(range(10)))}
        for domain in ('dispatch', 'settlement')} for start in ('S1', 'S2')}


class EscalationTail(unittest.TestCase):
    def test_nearest_rank_and_actual_chain(self):
        data = groups()
        for start in data:
            tasks = data[start]['dispatch']
            for i in range(10):
                tasks[str(i)]['short']['n'] = i + 1
            tasks['9']['short'] = row('short', False, False, 10, 3, 2)
            tasks['9']['fresh_full'] = row('fresh_full', False, True, 100, 4, 3)
            tasks['9']['fresh_retry'] = row('fresh_retry', True, True, 120, 5, 4)
        result = tail._analyze(data, True)
        fresh = result['domains']['dispatch']['starts']['S1']['fresh']
        insured = result['domains']['dispatch']['starts']['S1']['insured']
        self.assertEqual(fresh['tail']['inputs'], {'min': 1, 'p90': 9, 'max': 110})
        self.assertEqual(fresh['tail']['verdict_s']['max'], 5)
        self.assertEqual(fresh['tail']['extra_calls']['max'], 1)
        self.assertEqual(fresh['tail']['retries']['max'], 0)
        self.assertEqual(insured['tail']['inputs']['max'], 230)
        self.assertEqual(insured['tail']['outputs']['max'], 12)
        self.assertEqual(insured['tail']['verdict_s']['max'], 9)
        self.assertEqual(insured['tail']['retries']['max'], 1)
        self.assertFalse(result['screen'])
        self.assertEqual(result['domains']['dispatch']['paired_both_starts']['fresh']['lost'], 1)
        self.assertEqual(result['domains']['dispatch']['paired_both_starts']['insured']['lost'], 0)

    def test_untimed_omits_times_and_public_independent_failures(self):
        data = groups()
        for start in data:
            data[start]['settlement']['0']['short'] = row('short', True, False)
        result = tail._analyze(data, False)
        self.assertFalse(result['screen'])
        view = result['domains']['settlement']['starts']['S1']['fresh']
        self.assertNotIn('verdict_s', view['tail'])
        self.assertEqual(view['failures'], {'public': 0, 'independent': 1, 'hidden_only': 1})
        self.assertEqual(result['domains']['settlement']['paired_both_starts']['fresh']['discordant'], 1)
        self.assertEqual(result['domains']['settlement']['paired_both_starts']['fresh']['exact_two_sided_p'], 1)

    def test_timing_gate_and_unique_task_uncertainty(self):
        data = groups()
        for start in data:
            for domain in data[start]:
                for task in data[start][domain].values():
                    task['short']['verdict_s'] = 1.11
        result = tail._analyze(data, True)
        self.assertFalse(result['screen'])
        self.assertFalse(result['domains']['dispatch']['comparisons']['S1']['fresh']['S1']['passed'])
        self.assertEqual(tail._paired({str(i): True for i in range(5)},
                                      {str(i): False for i in range(5)})['exact_two_sided_p'], 0.0625)

    def test_mismatched_tasks_are_rejected(self):
        data = groups()
        del data['S2']['dispatch']['0']
        with self.assertRaises(Invalid):
            tail._analyze(data, False)


if __name__ == '__main__':
    unittest.main()

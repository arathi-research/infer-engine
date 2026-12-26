from copy import deepcopy
import json
import unittest

import deep256_campaign_costs as costs
from deep256_panel import CONTEXT, Invalid
from deep256_replay_drafts import replay
from test_deep256_campaign_costs import _sample, _trace


def _reduced(schedules=None, **kwargs):
    lines, rows = _trace(schedules, **kwargs)
    return costs.reduce_trace(lines, rows), rows


def _set(obj, path, value):
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


class ReplayDrafts(unittest.TestCase):
    def test_roundtrip_reports_only_aggregate_observed_work(self):
        schedule = {1: [(12, 'lookup', 3), (1, 'lookup', 0), (4, 'mtp', 2)]}
        left, lr = _reduced(schedule, terminal_match=True)
        right, rr = _reduced(schedule, salt=200, ms='999.123')
        results = replay(json.loads(json.dumps(left)), right, receipts=(lr, rr))
        self.assertEqual(results, json.loads(json.dumps(results)))
        self.assertEqual(results['changed_writers'], 0)
        self.assertTrue(all(w['kind'] == 'same' and w['offset'] is None for w in results['writers']))
        arm = dict(rounds=13, offered=19, accepted=5, out=24, widths={'1': 6, '2': 5, '4': 1, '12': 1},
                   sources=dict(single=dict(rounds=5, offered=0, accepted=0),
                                mtp=dict(rounds=6, offered=8, accepted=2),
                                lookup=dict(rounds=2, offered=11, accepted=3)))
        self.assertEqual(results['control'], arm)
        self.assertEqual(results['candidate'], arm)
        self.assertEqual(results['common'], dict(compared_rounds=13, rounds=13, offered=19, accepted=5, out=18))
        self.assertNotIn('writer-1', json.dumps(results))
        self.assertNotIn(left['writers'][0]['fingerprint'], json.dumps(results))

    def test_first_choice_split_or_end_bounds_observed_prefix(self):
        left, lr = _reduced({1: [(3, 'mtp', 1), (3, 'mtp', 1), (2, 'mtp', 0)],
                             2: [(3, 'mtp', 1), (4, 'mtp', 0)],
                             3: [(2, 'mtp', 0), (4, 'mtp', 0)], 4: [(1, 'single', 0)]})
        right, rr = _reduced({1: [(3, 'mtp', 1), (4, 'mtp', 0), (2, 'mtp', 0)],
                              2: [(3, 'mtp', 0), (1, 'single', 0), (2, 'mtp', 0)],
                              3: [(2, 'mtp', 0)], 4: [(1, 'lookup', 0)]})
        result = replay(left, right, receipts=[lr, rr])
        self.assertEqual(result['changed_writers'], 2)
        self.assertEqual(result['writers'], [
            dict(writer=1, kind='choice', compared_rounds=2, offset=2, before=[3, 'mtp'], after=[4, 'mtp']),
            dict(writer=2, kind='acceptance_split', compared_rounds=1, offset=0),
            dict(writer=3, kind='shorter_trace', compared_rounds=1, offset=1),
            dict(writer=4, kind='choice', compared_rounds=1, offset=0, before=[1, 'single'], after=[1, 'lookup']),
            dict(writer=5, kind='same', compared_rounds=2, offset=None),
            dict(writer=6, kind='same', compared_rounds=2, offset=None),
        ])
        self.assertEqual(result['common'], dict(compared_rounds=9, rounds=6, offered=5, accepted=1, out=7))
        self.assertEqual(replay(right, left)['writers'][2], result['writers'][2])

    def test_rejects_bad_quantities_shapes_and_fingerprints_before_comparison(self):
        arm, _ = _reduced()
        for path, value in (
                (('warm', 'rounds'), True), (('warm', 'n'), 28.0),
                (('delimiter', 'n'), True), (('delimiter', 'out'), 2),
                (('writers', 0, 'schedule', 0, 0), 2.0), (('writers', 0, 'schedule', 1, 0), True),
                (('writers', 0, 'schedule', 0, 2), False), (('writers', 0, 'schedule', 0), (2, 'mtp', 0)),
                (('writers', 0, 'rounds'), 2.0), (('writers', 0, 'out'), 4),
                (('writers', 0, 'offered'), True), (('writers', 0, 'accepted'), 1),
                (('writers', 0, 'widths', '1'), True), (('writers', 0, 'widths', '2'), 2),
                (('writers', 0, 'sources', 'single', 'offered'), False),
                (('writers', 0, 'sources', 'mtp', 'rounds'), 2),
                (('writers', 0, 'fingerprint'), arm['writers'][0]['fingerprint'].upper()),
                (('writers', 0, 'schedule', 0, 1), 'untrusted-private-source'),
                (('writers', 0, 'schedule', 0, 2), 2), (('writers', 0, 'schedule', 0, 0), 5),
                (('rounds',), 13), (('offered',), 7), (('accepted',), False),
                (('widths', '01'), 0), (('widths', '1'), 5), (('widths', '2'), 6.0),
                (('sources', 'mtp', 'offered'), 5), (('sources', 'lookup'), None),
                (('sources', 'single', 'accepted'), False), (('sources', 'single', 'rounds'), 7),
                (('sources', 'unknown'), dict(rounds=0, offered=0, accepted=0)), (('flush',), {})):
            with self.subTest(path=path):
                bad = deepcopy(arm)
                _set(bad, path, value)
                with self.assertRaises(Invalid) as caught:
                    replay(arm, bad)
                self.assertNotIn('untrusted-private-source', str(caught.exception))
        bad = deepcopy(arm)
        del bad['writers'][0]['sources']['lookup']
        with self.assertRaises(Invalid):
            replay(bad, arm)

    def test_caps_eos_counts_and_lookup_prefix_support(self):
        arm, _ = _reduced({1: [(1, 'lookup', 0)]})
        writer = arm['writers'][0]
        writer['n'] = CONTEXT - 768
        arm['warm']['n'], arm['delimiter']['n'] = CONTEXT - 32, CONTEXT - 192
        replay(arm, arm)
        for path, value in ((('warm', 'n'), CONTEXT - 31), (('delimiter', 'n'), CONTEXT - 191),
                            (('writers', 0, 'n'), CONTEXT - 767), (('writers', 0, 'n'), 2),
                            (('warm', 'out'), 3), (('warm', 'offered'), 7)):
            with self.subTest(path=path):
                bad = deepcopy(arm)
                _set(bad, path, value)
                with self.assertRaises(Invalid):
                    replay(bad, bad)
        arm['warm'].update(n=1, rounds=2, offered=12, accepted=1, out=4)
        replay(arm, arm)
        arm['warm'].update(accepted=0, out=3)
        with self.assertRaises(Invalid):
            replay(arm, arm)
        # The cap includes the initial output and EOS, not just trace rounds.
        edge, _ = _reduced({1: [(1, 'single', 0)] * 767})
        replay(edge, edge)
        edge['writers'][0]['out'] = 769
        with self.assertRaises(Invalid):
            replay(edge, edge)

    def test_roster_pairs_even_equal_prompt_lengths_and_binds_position(self):
        left, lr = _reduced()
        bad = deepcopy(left)
        bad['writers'][1], bad['writers'][2] = bad['writers'][2], bad['writers'][1]
        with self.assertRaises(Invalid):
            replay(left, bad)
        with self.assertRaises(Invalid):
            replay(bad, bad, receipts=(lr, lr))
        for path, value in ((('writers', 2, 'name'), left['writers'][1]['name']),
                            (('writers', 2, 'name'), 'tool1'), (('writers', 2, 'name'), 'Path/Answer'),
                            (('warm', 'name'), 'writer-9'), (('delimiter', 'name'), 'tool1')):
            with self.subTest(path=path, value=value):
                bad = deepcopy(left)
                _set(bad, path, value)
                with self.assertRaises(Invalid):
                    replay(bad, bad)
        for path, value in ((('warm', 'n'), 29), (('delimiter', 'n'), 109), (('delimiter', 'name'), 'tool0')):
            with self.subTest(path=path):
                bad = deepcopy(left)
                _set(bad, path, value)
                with self.assertRaises(Invalid):
                    replay(left, bad)

    def test_receipt_counts_and_no_cache_reuse_bind_both_arms_without_flush(self):
        left, lr = _reduced({1: [(3, 'mtp', 1)]})
        right, rr = _reduced({1: [(3, 'mtp', 0)]})
        replay(left, right, receipts=(lr, rr))
        for bad in ((rr,), (lr, rr[:-1]), (lr, [*rr, rr[1]]), (lr, lr), (rr, rr),
                    (lr, [rr[0], rr[2], rr[1], *rr[3:]]),
                    (lr, [rr[0], replace(rr[1], draft_n_accepted=False), *rr[2:]])):
            with self.assertRaises(Invalid):
                replay(left, right, receipts=bad)
        for index in (0, 1, 7):
            bad = deepcopy(rr)
            row = bad[index]
            row['native'].update(prompt_n=row['n'] - 1, cache_n=1)
            row['cached'] = 1
            with self.assertRaises(Invalid):
                replay(left, right, receipts=(lr, bad))
        for index, row in (
                (0, _sample('warm', 28, [(2, 'mtp', 0)])),
                (0, _sample('warm', 28, [(1, 'single', 0)] * 2)),
                (1, _sample('writer-1', 92, [(3, 'mtp', 0)])),
                (1, _sample('writer-1', 91, [(4, 'mtp', 0)])),
                (7, _sample('tool0', 107, [(1, 'single', 0)], 'tool_calls')),
                (7, _sample('tool', 108, [(1, 'single', 0)], 'tool_calls')),
                (7, replace(rr[-1], predicted_n=True)),
                (7, replace(rr[-1], draft_n_accepted=1)),
                (7, replace(rr[-1], draft_n=12))):
            bad = rr.copy()
            bad[index] = row
            with self.assertRaises(Invalid):
                replay(left, right, receipts=(lr, bad))
        # The complete tool header binds name and prompt, not tool draft work.
        tool = _sample('tool', 107, [(4, 'mtp', 2)], 'tool_calls')
        self.assertEqual(replay(left, right, receipts=(lr, [*rr[:-1], tool])), replay(left, right))


def replace(row, **native):
    return dict(row, native={**row['native'], **native})

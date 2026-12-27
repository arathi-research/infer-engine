from io import BytesIO
import unittest

from deep256_panel import Invalid
import deep256_profile_screen as screen
import deep256_route_boundaries as boundaries
from test_deep256_route_boundaries import _cycle, _receipt


def _read(rows):
    history = screen._History(list(range(10240)))
    stream = BytesIO(b''.join(raw for _, raw in rows))
    for shape, _ in rows:
        history.writer(stream, _receipt(shape))
    stream.seek(0)
    replay = boundaries._region(stream, sum(len(shape) for shape, _ in rows), (1,))
    return history, replay


class ObservedMembership(unittest.TestCase):
    def test_startup_disagreement_is_not_a_measured_transition(self):
        history, replay = _read([((1,), _cycle(1, 1))])
        result = history.summary(replay)
        self.assertEqual(result['first_disagreement'], dict(writer=1, dispatch=1, observed=0))
        self.assertIsNone(result['first_change'])
        self.assertEqual(result['pairs_in_both_states'], 0)
        self.assertEqual(result['totals']['initial_hot_miss'], 37)
        self.assertEqual(result['totals']['initial_cold_hit'], 21)
        self.assertFalse(result['screen'])
        self.assertFalse(result['bounds_available'])

    def test_identical_totals_can_hide_two_changes_in_one_layer(self):
        a = _cycle(1, 1)
        b = a.replace(b'0:1:0 1:1:1', b'0:1:1 1:1:0', 1)
        history, replay = _read([((1, 1, 1), a+b+a), ((1,), b)])
        result = history.summary(replay)
        self.assertEqual(result['first_change'], dict(writer=1, dispatch=321, previous_writer=1, observed=1))
        self.assertEqual(result['pairs_in_both_states'], 2)
        self.assertEqual(result['totals']['within'], 4)
        self.assertEqual(result['totals']['across'], 2)
        self.assertEqual(result['totals']['missed'], 160)
        self.assertEqual(result['totals']['active_groups'], 160)
        self.assertEqual(result['observed_pairs'], 320)
        replay['miss_histogram']['0'] = 1
        with self.assertRaisesRegex(Invalid, 'control'):
            history.summary(replay)

    def test_missing_writer_does_not_invent_evictions_or_reset_history(self):
        a = _cycle(1, 1)
        absent = a.replace(b'0:1:0 ', b'8:1:0 ')
        history, replay = _read([((1,), a), ((1,), absent), ((1,), _cycle(1, 0))])
        result = history.summary(replay)
        self.assertEqual(result['first_change'], dict(writer=3, dispatch=1, previous_writer=1, observed=1))
        self.assertEqual(result['totals']['across'], 40)
        self.assertEqual(result['writers'][1]['across'], 0)
        self.assertEqual(result['observed_pairs'], 360)

    def test_split_width_counts_groups_not_weighted_repetitions(self):
        data = _cycle(1, 0) + _cycle(12, 2)
        history, replay = _read([((1, 12), data)])
        totals = history.summary(replay)['totals']
        self.assertEqual(totals['groups'], 120)
        self.assertEqual(totals['active_groups'], 80)
        self.assertEqual(totals['missed'], 160)
        self.assertEqual(totals['missed_rows'], 960)
        self.assertEqual(totals['within'], 80)

    def test_unchanged_control_cannot_generate_a_rejection(self):
        h = screen._History([256*l+e for e in range(256) for l in range(40)])
        h.writer(BytesIO(_cycle(1, 0)), _receipt((1,)))
        with self.assertRaisesRegex(Invalid, 'no static rejection'):
            h.summary(boundaries._region(BytesIO(_cycle(1, 0)), 1, (1,)))

import json
import unittest

import deep256_campaign_costs as costs
from deep256_fixed_trace import EOS
from deep256_panel import Invalid


_DEFAULT = [(2, 'mtp', 0), (1, 'single', 0)]


def _sample(name, n, schedule, finish='stop'):
    accepted = sum(a for _, _, a in schedule)
    offered = sum(w - 1 for w, _, _ in schedule)
    out = 1 + len(schedule) + accepted
    return dict(name=name, n=n, out=out, finish=finish, cached=0,
                native=dict(prompt_n=n, cache_n=0, predicted_n=out, draft_n=offered, draft_n_accepted=accepted))


def _header(n):
    return f'# request prompt {n} df2 0 spec 4\n'


def _trace(schedules=None, *, salt=0, ms='1.125', terminal_match=False):
    schedules = schedules or {}
    rows, lines = [], []
    # The trace has no request ID; consecutive prompts can have the same count.
    for i, n in enumerate((28, 91, 147, 147, 215, 287, 301)):
        schedule = [(1, 'single', 0)] if i == 0 else schedules.get(i, _DEFAULT)
        rows.append(_sample(f'writer-{i}' if i else 'warm', n, schedule))
        lines.append(_header(n))
        p = n
        for j, (width, source, accepted) in enumerate(schedule):
            lookup = source == 'lookup'
            end = j + 1 == len(schedule)
            ids = [str(50 + salt + j + k) for k in range(12)]
            d = ids[:7]
            s = ids[:max(1, width - 1)] if lookup else []
            if end and terminal_match and accepted < width - 1:
                (s if lookup else d)[accepted] = EOS[0]
            out = ids[:accepted] + [EOS[0] if end else str(950 + salt)]
            probs = ['0.7500'] * (0 if lookup else width - 1)
            probs += ['0.3000'] * (7 - len(probs))
            columns = ''.join(' |' + ((' ' + ' '.join(x)) if x else '') for x in (probs, d, s, out))
            lines.append(f'R {p} {width} {accepted} {int(lookup)} {ms} {len(s)} {9 if lookup else 0}{columns}\n')
            p += accepted + 1
    rows.append(_sample('tool', 107, [(1, 'single', 0)], 'tool_calls'))
    lines.append(_header(107))
    return lines, rows


def _replace_line(lines, index, line):
    return [*lines[:index], line, *lines[index + 1:]]


class CampaignCosts(unittest.TestCase):
    def test_counts_bind_native_work_and_fingerprint_only_tracks_choices(self):
        schedule = [(4, 'mtp', 2), (1, 'single', 0), (5, 'lookup', 1), (12, 'lookup', 3), (1, 'lookup', 0)]
        result = costs.reduce_trace(*_trace({1: schedule}))
        writer = result['writers'][0]
        self.assertEqual(writer['schedule'], [list(step) for step in schedule])
        self.assertEqual((writer['offered'], writer['accepted'], writer['out']), (18, 6, 12))
        self.assertEqual(result['widths'], {'1': 7, '2': 5, '4': 1, '5': 1, '12': 1})
        self.assertEqual(result['sources'], dict(single=dict(rounds=6, offered=0, accepted=0),
                                                 mtp=dict(rounds=6, offered=8, accepted=2),
                                                 lookup=dict(rounds=3, offered=15, accepted=4)))
        variant = costs.reduce_trace(*_trace({1: schedule}, salt=73, ms='401.992'))
        self.assertEqual(result, variant)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertNotIn(EOS[0], json.dumps(result))
        self.assertEqual(costs.compare(result, variant)['changed_writers'], 0)

    def test_changes_are_distinct_aligned_writer_choices_not_offer_totals(self):
        left = costs.reduce_trace(*_trace({1: [(2, 'mtp', 0)], 2: [(3, 'mtp', 0), (2, 'mtp', 0)],
                                          3: [(3, 'mtp', 1), (4, 'mtp', 0)],
                                          4: [(2, 'mtp', 0), (4, 'mtp', 0)]}))
        right = costs.reduce_trace(*_trace({1: [(2, 'lookup', 0)], 2: [(2, 'mtp', 0), (3, 'mtp', 0)],
                                           3: [(3, 'mtp', 0), (1, 'single', 0), (2, 'mtp', 0)],
                                           4: [(2, 'mtp', 0)]}))
        result = costs.compare(left, right)
        self.assertEqual(result['changed_writers'], 2)
        self.assertEqual([w['kind'] for w in result['writers']],
                         ['choice', 'choice', 'acceptance_split', 'shorter_trace', 'same', 'same'])
        self.assertEqual(result['writers'][0]['candidate'], [2, 'lookup'])
        self.assertEqual(result['writers'][2]['compared_rounds'], 1)
        self.assertNotEqual(left['writers'][3]['fingerprint'], right['writers'][3]['fingerprint'])

    def test_equal_offer_and_acceptance_totals_do_not_mask_later_aligned_change(self):
        left = costs.reduce_trace(*_trace({1: [(3, 'mtp', 1), (3, 'mtp', 0), (2, 'mtp', 0)]}))
        right = costs.reduce_trace(*_trace({1: [(3, 'mtp', 1), (2, 'mtp', 0), (3, 'mtp', 0)]}))
        result = costs.compare(left, right)
        self.assertEqual(result['changed_writers'], 1)
        self.assertEqual(result['writers'][0]['offset'], 2)

    def test_complete_tool_header_ends_reduction_even_with_buffered_tail(self):
        lines, rows = _trace()

        def stream():
            yield from lines
            self.fail('reducer advanced beyond the delimiter')

        self.assertEqual(costs.reduce_trace(stream(), rows)['delimiter'], dict(name='tool', n=107))
        self.assertEqual(costs.reduce_trace([*lines, 'R partial'], rows), costs.reduce_trace(lines, rows))
        for bad in (lines[:-1], [*lines[:-1], lines[-1][:-1]], [*lines[:-1], _header(108)]):
            with self.assertRaises(Invalid):
                costs.reduce_trace(bad, rows)

    def test_rejects_missing_extra_or_shifted_requests_and_rounds(self):
        lines, rows = _trace()
        for bad in (
                [_header(47), *lines], lines[2:], lines[:2] + lines[5:], lines[:5] + lines[2:],
                lines[:3] + lines[4:], lines[:4] + lines[3:],
                _replace_line(lines, 3, lines[3].replace('R 91 ', 'R 90 ')),
                _replace_line(lines, 4, lines[4].replace('R 92 ', 'R 93 ')),
                _replace_line(lines, 2, lines[2].replace('df2 0', 'df2 1')),
                _replace_line(lines, 2, lines[2].replace('spec 4', 'spec 5')),
                _replace_line(lines, 4, lines[4][:-1])):
            with self.assertRaises(Invalid):
                costs.reduce_trace(bad, rows)

    def test_terminal_match_is_valid_only_at_exact_stop_boundary(self):
        for source in ('mtp', 'lookup'):
            lines, rows = _trace({1: [(3, source, 1)]}, terminal_match=True)
            costs.reduce_trace(lines, rows)  # EOS is the next matching draft; stop bound clipped it.
            for bad in (
                    _replace_line(lines, 3, lines[3].replace(EOS[0], '999')),
                    _replace_line(lines, 3, lines[3].rsplit(' | ', 1)[0] + f' | {EOS[0]} {EOS[0]}\n'),
                    [*lines[:4], lines[3], *lines[4:]]):
                with self.assertRaises(Invalid):
                    costs.reduce_trace(bad, rows)
        lines, rows = _trace({1: [(3, 'mtp', 1), (1, 'single', 0)]})
        for bad in (
                lines[3].rsplit(' | ', 1)[0] + f' | 50 {EOS[0]}\n',  # early EOS
                lines[3].rsplit(' | ', 1)[0] + ' | 50 51\n',  # a matching draft falsely rejected mid-request
                lines[3].rsplit(' | ', 1)[0] + ' | 49 950\n'):  # accepted prefix does not match
            with self.assertRaises(Invalid):
                costs.reduce_trace(_replace_line(lines, 3, bad), rows)

    def test_native_round_shape_and_receipt_reconciliation(self):
        lines, rows = _trace({1: [(5, 'lookup', 1), (2, 'mtp', 0)]})
        for old, new in ((' 5 1 1 ', ' 7 1 1 '), (' 4 9 |', ' 4 0 |'), (' | 50 51 52 53 |', ' | 49 51 52 53 |'),
                         (' | 50 51 52 53 |', ' | 50 51 52 |'), (' 1.125 ', ' nan '), (' 0.3000', ' -0.3000'),
                         (' 0.3000', '\n0.3000'), (' | 50 51 52 53 54 55 56 |', ' | 50 51 52 53 54 55 bogus |')):
            with self.assertRaises(Invalid):
                costs.reduce_trace(_replace_line(lines, 3, lines[3].replace(old, new)), rows)
        rounded = lines[4].replace('0.7500', '0.5000', 1)
        costs.reduce_trace(_replace_line(lines, 4, rounded), rows)
        for wrong in (rounded.replace('0.5000', '0.4999', 1),
                      rounded.replace('0.3000', '0.5001', 1)):
            with self.assertRaises(Invalid):
                costs.reduce_trace(_replace_line(lines, 4, wrong), rows)
        for row in (dict(rows[1], finish='length'), dict(rows[1], cached=1),
                    dict(rows[1], native=dict(rows[1]['native'], draft_n=6)),
                    dict(rows[1], native=dict(rows[1]['native'], draft_n_accepted=0)),
                    dict(rows[1], native=dict(rows[1]['native'], draft_n_accepted=1.0))):
            with self.assertRaises(Invalid):
                costs.reduce_trace(lines, [rows[0], row, *rows[2:]])

    def test_receipt_roster_cannot_duplicate_drop_or_swap_writers(self):
        lines, rows = _trace()
        duplicate = [*rows[:2], dict(rows[2], name=rows[1]['name']), *rows[3:]]
        for roster in (duplicate, rows[:-1], [*rows, rows[-1]], [rows[0], rows[2], rows[1], *rows[3:]]):
            with self.assertRaises(Invalid):
                costs.reduce_trace(lines, roster)
        other = [*rows[:2], dict(rows[2], name='other-writer'), *rows[3:]]
        with self.assertRaises(Invalid):
            costs.compare(costs.reduce_trace(lines, rows), costs.reduce_trace(lines, other))

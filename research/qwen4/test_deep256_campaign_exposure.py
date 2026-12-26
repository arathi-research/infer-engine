import json
import unittest

from deep256_campaign_exposure import audit
from deep256_panel import Invalid


def _panel(drafting=True):
    rows = []
    lines = []
    for i, name in enumerate(['warm', *(f'writer-{j}' for j in range(22)), 'tool']):
        prompt, out = 50 + i, 2 if name == 'warm' else 8
        offered, accepted = (6, 3) if drafting and 0 < i < 23 else (0, 0)
        rows.append(dict(name=name, n=prompt, out=out, cached=0, answer='private answer hash',
                         native=dict(prompt_n=prompt, predicted_n=out, cache_n=0,
                                     draft_n=offered, draft_n_accepted=accepted)))
        lines.append(f'strata serve: prompt {prompt} tokens = 0 reused + {prompt} read in 4 ms (12.3 tok/s), '
                     f'{out} generated in 5 ms (8.5 tok/s), drafts accepted {accepted} of {offered}, 0 checkpoints')
    return rows, lines


def _log(lines):
    return '\n'.join(lines) + '\n'


def _suffix(windows, accepted, offered):
    return f'strata serve: suffix drafts: {windows} windows, {accepted} of {offered} drafts accepted'


class ExposureTest(unittest.TestCase):
    def test_summary_binds_nonadjacent_suffix_and_measures_both_sources(self):
        rows, lines = _panel()
        lines[1] = '  ' + lines[1].replace(' ', '\t') + '\r'
        lines[2:2] = ['strata serve: decode expert cache hit rate: 88.0% (88 hits / 100 lookups); other detail',
                      _suffix(2, 0, 3)]
        lines.insert(0, 'strata serve: prompt room: this prompt reads as it always did')
        result = audit('S', _log(lines), rows)
        self.assertEqual((result['offered'], result['accepted']), (132, 66))
        self.assertEqual((result['suffix_offered'], result['suffix_accepted'], result['suffix_windows']), (3, 0, 2))
        self.assertEqual((result['non_suffix_offered'], result['non_suffix_accepted']), (129, 66))
        self.assertEqual((result['offers_by_writer'], result['suffix_offers_by_writer']), (22, 1))
        output = json.dumps(result)
        self.assertNotIn(rows[1]['answer'], output)
        self.assertNotIn(rows[1]['name'], output)
        self.assertNotIn('strata serve:', output)

    def test_enforces_selected_mode_and_writer_exposure(self):
        rows, lines = _panel()
        self.assertEqual(audit('M', _log(lines), rows)['non_suffix_offers_by_writer'], 22)
        for mode, log in [('S', lines), ('M', lines[:2] + [_suffix(1, 1, 1)] + lines[2:]), ('N', lines)]:
            with self.subTest(mode=mode), self.assertRaises(Invalid):
                audit(mode, _log(log), rows)
        rows[1]['native'].update(draft_n=0, draft_n_accepted=0)
        lines[1] = lines[1].replace('3 of 6', '0 of 0')
        with self.assertRaises(Invalid):
            audit('M', _log(lines), rows)

    def test_warm_and_tool_are_bound_but_do_not_substitute_for_writer_exposure(self):
        for i in (0, -1):
            rows, lines = _panel()
            rows[i]['native'].update(draft_n=1, draft_n_accepted=0)
            lines[i] = lines[i].replace('0 of 0', '0 of 1')
            lines.insert(1 if i == 0 else len(lines), _suffix(1, 0, 1))
            with self.subTest(index=i), self.assertRaises(Invalid):
                audit('S', _log(lines), rows)
            rows, lines = _panel(drafting=False)
            rows[i]['native'].update(draft_n=1, draft_n_accepted=0)
            lines[i] = lines[i].replace('0 of 0', '0 of 1')
            with self.subTest(index=i), self.assertRaises(Invalid):
                audit('N', _log(lines), rows)

    def test_missing_sse_drafts_only_allowed_with_explicit_native_zero(self):
        rows, lines = _panel(drafting=False)
        del rows[5]['native']['draft_n'], rows[5]['native']['draft_n_accepted']
        result = audit('N', _log(lines), rows)
        self.assertEqual((result['offered'], result['offers_by_writer'], result['sse_draft_rows']), (0, 0, 23))
        no_counts = lines.copy()
        no_counts[5] = no_counts[5].replace('drafts accepted 0 of 0, ', '')
        with self.assertRaises(Invalid):
            audit('N', _log(no_counts), rows)
        rows[5]['native']['draft_n'] = 0
        with self.assertRaises(Invalid):
            audit('N', _log(lines), rows)
        rows, lines = _panel()
        del rows[5]['native']['draft_n'], rows[5]['native']['draft_n_accepted']
        with self.assertRaises(Invalid):
            audit('M', _log(lines), rows)

    def test_rejects_malformed_or_unbound_summaries(self):
        rows, lines = _panel()
        broken = (
            lines[:-1], lines + lines[-1:], lines[:1] + lines[2:3] + lines[1:2] + lines[3:],
            lines[:-1] + [lines[-1].replace('+ 73 read', '+ 72 read')],
            lines[:-1] + [lines[-1] + ' (cancelled)'],
            lines[:-1] + [lines[-1].replace('0 reused + 73', '1 reused + 72')],
        )
        for i, log in enumerate(broken):
            with self.subTest(case=i), self.assertRaises(Invalid):
                audit('M', _log(log), rows)
        with self.assertRaises(Invalid):
            audit('M', _log(lines[:-1]), rows[:-1])

    def test_requires_exact_sse_tokens_and_drafts_including_warm_and_tool(self):
        for i, key, value in ((0, 'draft_n', 1), (-1, 'draft_n_accepted', 1), (-1, 'predicted_n', 9),
                              (0, 'cache_n', 1), (2, 'prompt_n', 52.0), (3, 'cache_n', False)):
            rows, lines = _panel()
            rows[i]['native'][key] = value
            with self.subTest(index=i, key=key), self.assertRaises(Invalid):
                audit('M', _log(lines), rows)
        rows, lines = _panel()
        rows[1]['out'] += 1
        with self.assertRaises(Invalid):
            audit('M', _log(lines), rows)

    def test_rejects_matching_but_impossible_total_drafts(self):
        for offered, accepted in ((6, 7), (15, 9)):
            rows, lines = _panel()
            rows[1]['native'].update(draft_n=offered, draft_n_accepted=accepted)
            lines[1] = lines[1].replace('3 of 6', f'{accepted} of {offered}')
            with self.subTest(offered=offered, accepted=accepted), self.assertRaises(Invalid):
                audit('M', _log(lines), rows)

    def test_rejects_orphan_duplicate_malformed_and_impossible_suffix_counters(self):
        rows, lines = _panel()
        valid = _suffix(1, 1, 1)
        with self.assertRaises(Invalid):
            audit('S', _log([valid] + lines), rows)
        for extra in ([valid, valid], ['strata serve: suffix drafts: truncated'], [_suffix(0, 0, 0)],
                      [_suffix(2, 0, 1)], [_suffix(1, 2, 1)], [_suffix(1, 4, 4)], [_suffix(1, 0, 7)],
                      [_suffix(2, 0, 4)],
                      ['strata serve: lookup chain: 0 of 1 windows, 0 of 0 chained drafts accepted']):
            with self.subTest(evidence=extra), self.assertRaises(Invalid):
                audit('S', _log(lines[:2] + extra + lines[2:3] + [valid] + lines[3:]), rows)

    def test_stock_requires_non_suffix_exposure(self):
        rows, lines = _panel()
        lines[1:-1] = [entry for line in lines[1:-1] for entry in (line, _suffix(2, 3, 6))]
        with self.assertRaises(Invalid):
            audit('S', _log(lines), rows)


if __name__ == '__main__':
    unittest.main()

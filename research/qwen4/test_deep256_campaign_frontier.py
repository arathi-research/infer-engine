from io import BytesIO
from pathlib import Path
import unittest

import deep256_campaign_frontier as frontier
import deep256_campaign_guard as guard
from deep256_panel import Invalid
import test_deep256_campaign_policy as recipes
from test_deep256_campaign_placement import panel
import test_deep256_forced_picks as choices
import test_deep256_route_boundaries as boundaries


def evidence(label):
    lines, rows = panel()
    row = rows[0]
    row['native'].update(draft_n=3, draft_n_accepted=0)
    row.update(prompt='a'*64, request='b'*64, thought=0, finish='stop', answer=frontier.campaign.p.digest(['OK', '', '']))
    saved = dict(warm=row, taps=[1, 2, 0], routes=[3, 4, 1024])
    binding = dict(render=row['prompt'], request=row['request'], n=28, cap=32)
    header = [*lines[1:5], lines[6], 'FileExpertSource: mapped pinned cache complement ready: resident 10.15 GiB, '
              'pinned 10.15 GiB in 6 s; page-locked and mapped']
    summary = next(s for s in lines if s.startswith('strata serve: prompt 28 tokens'))
    candidate = label.startswith('B')
    count = ('90.9% (1440 hits / 1584 lookups); 16 more read by the GPU over PCIe or from another GPU '
             '(1.0% of all 1600 routed)') if candidate else '90.0% (1440 hits / 1600 lookups)'
    log = '\n'.join([*header, summary, 'strata serve: decode expert cache hit rate: ' + count,
                     'strata follow: 2 rows on the forced text, 0 of their picks were the forced token (0.00%)'])
    taps = [['a'*64]*39 for _ in range(29)]
    if candidate:
        taps[12][2] = 'b'*64
    receipt = dict(panel=guard.digest(saved), picks=choices.parsed(), taps=dict(sha256=taps),
                   prompt=dict(planned_integer=0, planned_minimum=10, first_possible_group=[0, 2]))
    return saved, binding, log, receipt


class Frontier(unittest.TestCase):
    def test_setup_mirrors_observation_settings_and_bounds_each_remaining_start(self):
        fixture = recipes.Plan()
        fixture.setUp()
        run = Path('trial')
        spec = frontier.prepare(fixture.stock, run, guard.FRONTIER)
        self.assertLess(spec['minimum_s'] + guard.RESERVE, guard.limit(guard.FRONTIER))
        self.assertEqual(spec['remaining_s'], [spec['arm_s'] * i for i in (4, 3, 2, 1)])
        for label in spec['order']:
            env = spec['env'][label]
            self.assertEqual(env.get('STRATA_PCIE_MIN1'), '1' if label.startswith('B') else None)
            self.assertEqual(env['STRATA_VERIFY_DEVICE_HITS'], '0')
            self.assertEqual(env['STRATA_FOLLOW'], str(run/'comparison'/frontier.FORCE))
            self.assertEqual(Path(env['STRATA_TAP_FILE']).parent, run/'comparison'/label)
        with self.assertRaises(Invalid):
            frontier.prepare(spec['trial'], run, guard.FRONTIER)

    def test_unchanged_forced_text_does_not_conceal_actual_mismatch(self):
        observations, receipts = {}, {}
        for label in ('A1', 'B1', 'B2', 'A2'):
            saved, binding, log, receipts[label] = evidence(label)
            observations[label] = frontier.audit(label, saved, binding, log, receipts[label])
        result = frontier.compare(receipts, observations)
        self.assertFalse(result['passed'])
        self.assertEqual(result['counts']['B2']['pool'], 144)
        self.assertEqual(result['picks']['forced_agreement']['A1'], [False, False])
        self.assertEqual(result['taps']['first_repeatable']['by_position'], [12, 2])
        del receipts['B2']
        with self.assertRaises(Invalid):
            frontier.compare(receipts, observations)

    def test_misbound_echo_or_missing_exposure_cannot_count(self):
        saved, binding, log, receipt = evidence('A1')
        for label, obs in [('B1', log), ('A1', log.replace('0 of their picks', '1 of their picks')),
                           ('A1', log.replace('9400 slots', '9300 slots')), ('A1', log + '\n' + log),
                           ('A1', log.replace('0 of 3', '0 of 2')), ('A1', log.replace('1440 hits', '1450 hits'))]:
            with self.assertRaises(Invalid):
                frontier.audit(label, saved, binding, obs, receipt)
        for edits in [dict(answer='f'*64), dict(n=26), dict(cached=1), dict(thought=1)]:
            changed = dict(saved, warm=dict(saved['warm'], **edits))
            with self.assertRaises(Invalid):
                frontier.audit('A1', changed, binding, log, dict(receipt, panel=guard.digest(changed)))

    def test_prompt_bounds_exclude_startup_and_decode_even_with_a_buffered_tail(self):
        start = boundaries._region(boundaries._STARTUP, 7)
        prompt = boundaries._region((12, 12, 3), 2)
        data = start + prompt + boundaries._cycle(1, 2)[:64]
        got = frontier._prompt_routes(BytesIO(data), len(start) - 1024)
        self.assertEqual(got, dict(planned_integer=0, planned_minimum=27*40, first_possible_group=[0, 0]))
        for offset, raw in ((len(start)+1, data), (len(start)-4097, data), (len(start), start+prompt),
                            (len(start), start+boundaries._region((12, 3, 12), 2)+b'x')):
            with self.assertRaises(Invalid):
                frontier._prompt_routes(BytesIO(raw), offset)

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_policy as policy
from deep256_panel import Invalid
import test_deep256_campaign_mtp as mtp_tests
import test_deep256_campaign_pairs as pair_tests


class Plan(unittest.TestCase):
    def setUp(self):
        fixture = mtp_tests.Recipes()
        fixture.setUp()
        self.stock = fixture.stock
        self.stock['args'][:0] = ['--expert-cache', 'auto', '--expert-profile', 'profile',
                                  '--resident-experts', '--prefill', 'auto']
        self.run = Path('trial')

    def test_only_probes_trace_and_no_placement_or_drafter_change(self):
        original = copy.deepcopy(self.stock)
        plan = policy.prepare(self.stock, self.run, 'draft-costs')
        self.assertEqual(self.stock, original)
        self.assertEqual(plan['command'], policy.mtp.Profile.SOLO.argv(original))
        for start in ('1', '2'):
            self.assertEqual(plan['env']['A'+start], {})
            self.assertEqual(plan['env']['B'+start], {'STRATA_SPEC_FIXED': '1'})
        for label in ('A0', 'B0'):
            self.assertEqual(plan['env'][label], dict(plan['env'][label[0]+'1'],
                             STRATA_SPEC_TRACE=str(self.run/'comparison'/label/'spec.tmp')))
        self.assertEqual(plan['remaining_s'], [650, 555, 460, 365, 270, 195])
        self.assertEqual(plan['minimum_s'], 670)
        self.assertLess(plan['minimum_s'], policy.guard.limit('draft-costs')-policy.guard.RESERVE)

    def test_placement_retains_adaptive_drafting_without_trace_or_forced_fraction(self):
        plan = policy.prepare(self.stock, self.run, 'expert-placement')
        self.assertEqual(plan['order'], ['A1', 'B1', 'B2', 'A2'])
        self.assertFalse(plan['diagnostic'])
        self.assertEqual(plan['command'], policy.mtp.Profile.SOLO.argv(self.stock))
        for start in ('1', '2'):
            self.assertEqual(plan['env']['A'+start], {})
            self.assertEqual(plan['env']['B'+start], {'STRATA_VERIFY_DEVICE_HITS': '0'})
        self.assertEqual(plan['remaining_s'], [540, 435, 330, 225])
        self.assertEqual(plan['minimum_s'], 560)
        self.assertLess(plan['minimum_s'], policy.guard.limit('expert-placement')-policy.guard.RESERVE)

    def test_fixed_share_does_not_change_stock_or_expose_other_interventions(self):
        original = copy.deepcopy(self.stock)
        spec = policy.prepare(self.stock, self.run, policy.guard.MINIMUM)
        self.assertEqual(self.stock, original)
        self.assertEqual(spec['trial'], dict(original, args=[*original['args'], '--pcie-frac', '0.15']))
        self.assertEqual(spec['command'], policy.mtp.Profile.SOLO.argv(spec['trial']))
        self.assertEqual(spec['order'], ['A1', 'B1', 'B2', 'A2'])
        self.assertEqual(spec['remaining_s'], [540, 435, 330, 225])
        self.assertLess(spec['minimum_s'], policy.guard.limit(policy.guard.MINIMUM)-policy.guard.RESERVE)
        self.assertFalse(spec['diagnostic'])
        for label in spec['order']:
            expected = {'STRATA_VERIFY_DEVICE_HITS': '0'}
            if label.startswith('B'):
                expected['STRATA_PCIE_MIN1'] = '1'
            self.assertEqual(spec['env'][label], expected)
        for flag in ('--expert-profile', '--prefill', '--resident-experts'):
            bad = copy.deepcopy(original)
            bad['args'].remove(flag)
            with self.assertRaises(Invalid):
                policy.prepare(bad, self.run, policy.guard.MINIMUM)
        with self.assertRaises(Invalid):
            policy.prepare(spec['trial'], self.run, policy.guard.MINIMUM)
        with self.assertRaises(Invalid):
            policy.prepare(dict(original, extra_env={'STRATA_PCIE_MIN1': '1'}), self.run, policy.guard.MINIMUM)

    def test_confounded_or_unknown_settings_fail_before_worker_start(self):
        for flag in ('--pcie-frac', '--deterministic', '--expert-cache', '--no-pool', '--draft-costs'):
            with self.subTest(flag=flag), self.assertRaises(Invalid):
                policy.prepare(dict(self.stock, args=[flag, '1', *self.stock['args']]), self.run, 'draft-costs')
        with self.assertRaises(Invalid):
            policy.prepare(dict(self.stock, extra_env={'STRATA_SPEC_FIXED': '1'}), self.run, 'draft-costs')
        with self.assertRaises(Invalid):
            policy.prepare(self.stock, self.run, 'other')

    def test_diagnostic_delimiter_and_bounded_flush_are_not_graded(self):
        fixture = mtp_tests.Serial()
        fixture.setUp()
        with patch.object(policy.c, 'grade', side_effect=AssertionError('unexpected grade')):
            probe = policy._probe(fixture.response, lambda: 300, fixture.rows.append, None, None,
                                  fixtures=fixture, manifest=fixture.manifest)
        self.assertEqual([r['request'] for r in probe['probe']],
                         [fixture.manifest[i]['request'] for i in (0, 1, 2, 3, 4, 5, 6, 23, 16)])
        self.assertEqual(probe['probe'][-2]['finish'], 'tool_calls')
        self.assertNotIn('private', str(probe))
        with self.assertRaisesRegex(Invalid, 'insufficient request'):
            policy._probe(fixture.response, lambda: 6, fixture.rows.append, None, None,
                          fixtures=fixture, manifest=fixture.manifest)

    def test_failed_or_malformed_probe_never_leaves_a_trace(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root).resolve()
            plan = dict(trial=self.stock, spec=policy.prepare(self.stock, work.parent, 'draft-costs'))
            win = SimpleNamespace(work=work, plan=plan)
            for label in ('A0', 'B0'):
                def arm(name, cfg, measure, validate):
                    trace.parent.mkdir()
                    trace.write_text('broken\n')
                    trace.chmod(0o600)
                    if name == 'A0':
                        raise Invalid('interrupted probe')
                    return {'probe': []}
                win.arm = arm
                trace = work/label/'spec.tmp'
                with self.assertRaises(Invalid):
                    policy._worker(win, label, None, None)
                self.assertFalse(trace.exists())


class Decision(unittest.TestCase):
    def setUp(self):
        fixture = pair_tests.PairsTest()
        fixture.setUp()
        self.manifest = fixture.manifest
        self.panels = {k: copy.deepcopy(fixture.panels['S1']) for k in policy.MEASURED}
        for label, panel in self.panels.items():
            for row in panel['cases']:
                row['visible_ttft_s'] = row['ttft_s']
            if label.startswith('B'):
                panel['wall_s'] = 40.
                for row in panel['cases']:
                    row.update(reply_s=1.2, verdict_s=1.6)
        self.proof = {k: dict(placement=dict(expert_slots=9400, experts=10240, prefill_max=3072, prefill_nt=8,
                                             misses=10, offloaded=0),
                              schedule={}) for k in (*policy.MEASURED, *policy.PROBES)}

    def evaluate(self, changed=3):
        with patch.object(policy.costs, 'compare', return_value={'changed_writers': changed}):
            return policy.evaluate('draft-costs', self.panels, self.manifest, self.proof)

    def mark_incorrect(self, label, i):
        self.panels[label]['cases'][i].update(verified=False, primary=False, code='mismatch', answer='c'*64)

    def test_actual_misses_must_reach_gpu_in_both_trial_workers_only(self):
        evidence = {k: self.proof[k] for k in policy.MEASURED}

        def compare():
            return policy.evaluate('expert-placement', self.panels, self.manifest, evidence)

        evidence['B1']['placement']['offloaded'] = 3
        with self.assertRaisesRegex(Invalid, 'offload'):
            compare()
        evidence['B2']['placement']['offloaded'] = 2
        r = compare()
        self.assertTrue(r['eligible'] and r['speed'])
        self.assertIsNone(r['schedule'])
        evidence['A2']['placement']['offloaded'] = 1
        with self.assertRaisesRegex(Invalid, 'offload'):
            compare()
        evidence['A2']['placement'].update(offloaded=0, misses=0)
        with self.assertRaisesRegex(Invalid, 'offload'):
            compare()
        with self.assertRaisesRegex(Invalid, 'incomplete'):
            policy.evaluate('expert-placement', self.panels, self.manifest, self.proof)

    def test_two_clean_gains_need_actual_scheduling_exposure(self):
        win = self.evaluate()
        self.assertTrue(win['eligible'] and win['speed'])
        self.assertFalse(win['passed'] or win['quality'])
        self.assertAlmostEqual(win['contrasts']['B2']['ratio'], 1.25)
        self.assertFalse(self.evaluate(0)['eligible'])
        self.panels['B2']['wall_s'] = 49.
        self.assertFalse(self.evaluate()['eligible'])

    def test_changed_placement_or_missing_clock_is_not_a_valid_screen(self):
        for key in ('expert_slots', 'prefill_max', 'prefill_nt'):
            self.proof['B1']['placement'][key] += 1
            with self.assertRaisesRegex(Invalid, 'capacity'):
                self.evaluate()
            self.proof['B1']['placement'][key] -= 1
        self.panels['A2']['wall_s'] = 44.
        with self.assertRaisesRegex(Invalid, 'clock'):
            self.evaluate()

    def test_lost_solve_replica_drift_and_changed_outputs_veto_speed(self):
        self.mark_incorrect('B1', 0)
        r = self.evaluate()
        self.assertFalse(r['eligible'])
        self.assertEqual(r['drift']['B']['verified'], 1)
        self.mark_incorrect('B2', 0)
        self.assertFalse(self.evaluate()['eligible'])
        self.setUp()
        self.panels['A2']['cases'][0]['answer'] = 'b'*64
        self.assertFalse(self.evaluate()['eligible'])
        self.setUp()
        for key in ('B1', 'B2'):
            self.panels[key]['cases'][0]['answer'] = 'b'*64
        self.assertFalse(self.evaluate()['eligible'])

    def test_separate_quality_gate_requires_repeatable_solves_and_matched_latency(self):
        for label in ('A1', 'A2'):
            self.mark_incorrect(label, 0)
            self.mark_incorrect(label, 1)
        r = self.evaluate()
        self.assertTrue(r['eligible'] and r['quality'])
        self.assertFalse(r['speed'])
        for row in self.panels['B2']['cases'][2:]:
            row['visible_ttft_s'] = 1.1
        self.assertFalse(self.evaluate()['eligible'])


if __name__ == '__main__':
    unittest.main()

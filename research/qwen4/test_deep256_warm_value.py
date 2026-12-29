import copy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deep256_panel as p
import deep256_warm_value as warm_value
from test_deep256_cta_panel import PortablePanel


class WarmValueTest(unittest.TestCase):
    def setUp(self):
        fixture = PortablePanel()
        panel = fixture.measure()
        for row in panel['cases'][16:]:
            row['verdict_s'] = 10
        for row in panel['long']:
            row['verdict_s'] = 5
            row['cached'] = 220000
            row['native'].update(cache_n=220000, prompt_n=row['n']-220000)
        panel['wall_s'] = sum(r['verdict_s'] for r in panel['cases']) + panel['tool_s'] + 6
        panel['long_wall_s'] = 150
        self.panels = {'A1': panel, 'A2': copy.deepcopy(panel)}
        self.plan = dict(issue=89, track='cta-engine', cases=fixture.manifest,
                         spec=dict(long_manifest=fixture.long_manifest))
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.hashes = {}
        patcher = patch.object(warm_value.sources, '_SHA256', self.hashes)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write(self, path, label, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        self.hashes[label] = sha256(raw).hexdigest()

    def _freeze(self):
        self._write(self.root/'plan.json', 'direct_plan', self.plan)
        for arm, panel in self.panels.items():
            self._write(self.root/'comparison'/arm/'panel.json', 'direct_'+arm, panel)

    def _study(self):
        self._freeze()
        return warm_value.study(self.root)

    def test_exact_gain_boundary_charges_overheads_on_the_right_side(self):
        result = self._study()
        self.assertTrue(result['screen'])
        arm = result['arms']['A1']
        cold, warm = arm['cold'], arm['warm']
        self.assertEqual((cold['verdict_s'], cold['batch_s'], cold['short_unexplained_batch_s']), (60, 66, 6))
        self.assertEqual((warm['repeat_batch_s'], warm['one_time_s'], warm['unassigned_long_s']), (30, 120, 118))
        self.assertEqual(warm['first_batch_s'], 150)
        self.assertEqual((cold['native_cache_hits'], warm['native_cache_hits']), (0, 1320000))
        self.assertEqual((cold['native_fresh_reads'], warm['native_fresh_reads']),
                         (768, sum(r['n']-220000 for r in self.panels['A1']['long'])))
        self.assertEqual(result['conditional_projection']['minimum_batches_to_break_even_in_both_arms'], 4)
        self.panels['A2']['long_wall_s'] += .000001
        result = self._study()
        self.assertTrue(result['arms']['A1']['screen'])
        self.assertFalse(result['screen'])

    def test_break_even_is_inclusive_and_can_be_impossible(self):
        self.panels['A1']['long_wall_s'] = 138  # 108/36 = exactly three batches.
        for row in self.panels['A2']['long']:
            row['verdict_s'] = 11  # Recurring warm and cold costs are both 66 s.
        result = self._study()
        self.assertEqual(result['arms']['A1']['conditional_projection']['minimum_batches_to_break_even'], 3)
        self.assertIsNone(result['arms']['A2']['conditional_projection']['minimum_batches_to_break_even'])
        self.assertIsNone(result['conditional_projection']['minimum_batches_to_break_even_in_both_arms'])

    def test_equal_verified_counts_cannot_hide_identity_losses(self):
        panel = self.panels['A2']
        for row in (panel['cases'][16], panel['long'][1]):
            row.update(primary=False, verified=False, code='format')
        failed = panel['long'][1]
        failed.update(answer=p.digest('different reply'), ttft_s=.75, visible_ttft_s=.75, reply_s=2.5)
        for row in panel['long'][2:4]:
            row.update(ttft_s=.75, visible_ttft_s=.75, reply_s=2.5)
        result = self._study()
        arm = result['arms']['A2']
        self.assertEqual((arm['cold']['verified'], arm['warm']['verified']), (5, 5))
        self.assertEqual(arm['changes'], dict(answer_identity_changed=1, verified_gained=1, verified_lost=1))
        self.assertEqual(result['stock_bracket_answer_identity_changed'], dict(cold=0, warm=1))
        self.assertEqual((arm['warm']['receipts'], arm['warm']['normal_finish']), (6, 6))
        self.assertEqual((arm['warm']['median_ttft_s'], arm['warm']['median_reply_wall_s']), (.625, 2.25))
        self.assertFalse(result['screen'])
        rendered = json.dumps(result)
        self.assertNotIn(failed['answer'], rendered)
        self.assertNotIn(failed['name'], rendered)

    def test_rejects_input_drift_or_partial_receipts_or_wall_missing_seed(self):
        saved = copy.deepcopy(self.panels['A2'])
        for mutate, message in (
                (lambda panel: panel['long'][0].update(request=p.digest('wrong request')), 'case identity'),
                (lambda panel: panel['long'].pop(), 'incomplete CTA panel'),
                (lambda panel: panel.update(long_wall_s=30), 'serial panel wall')):
            with self.subTest(message=message):
                self.panels['A2'] = copy.deepcopy(saved)
                mutate(self.panels['A2'])
                with self.assertRaisesRegex(p.Invalid, message):
                    self._study()

    def test_rejects_changed_source_bytes(self):
        self._freeze()
        path = self.root/'comparison'/'A2'/'panel.json'
        path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(p.Invalid, 'frozen source drift'):
            warm_value.study(self.root)


if __name__ == '__main__':
    unittest.main()

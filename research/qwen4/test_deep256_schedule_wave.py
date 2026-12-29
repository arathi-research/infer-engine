from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deep256_panel import Invalid
import deep256_schedule_wave as wave
from test_deep256_cta_panel import PortablePanel


def replay(lengths, durations, verified, start=0):
    order = wave._shortest_first(lengths)
    return wave._wave([dict(verified=v) for v in verified], [wave._seconds(t) for t in durations],
                      order, wave._seconds(start))


class ScheduleWaveTest(unittest.TestCase):
    def test_equal_prompts_keep_arrival_order_despite_future_failures_and_costs(self):
        lengths = [20, 10, 10]
        result = replay(lengths, [8, 6, 1], [True, False, True], start=2)
        self.assertEqual(result['fcfs']['mean_s'], 43/3)  # 10, 16, 17
        self.assertEqual(result['prompt']['mean_s'], 34/3)  # 8 (failed), 9, 17
        self.assertEqual(result['prompt']['first_verified_s'], 9)
        self.assertEqual(result['oracle']['mean_s'], 29/3)
        self.assertEqual(result['mean_regret_s'], 5/3)
        self.assertTrue(result['screen'])
        changed = replay(lengths, [1, 8, 3], [True, True, False], start=2)
        self.assertEqual(changed['prompt']['first_verified_s'], 10)
        self.assertEqual(changed['prompt']['mean_s'], (10+13+14)/3)
        self.assertFalse(changed['screen'])

    def test_inclusive_mean_gate_and_no_verified_completion(self):
        args = ([2, 1], [5, 3], [True, True])
        self.assertTrue(replay(*args, start=3.5)['screen'])  # 10 to 9 seconds
        self.assertFalse(replay(*args, start=3.500001)['screen'])
        failed = replay([2, 1], [5, 3], [False, False])
        self.assertIsNone(failed['prompt']['first_verified_s'])
        self.assertEqual(failed['prompt']['wall_s'], 8)
        self.assertFalse(failed['screen'])

    def test_nearest_rank_tail_can_veto_lower_mean(self):
        result = replay([2]+[1]*17+[4, 3], [10]+[1]*18+[10], [True]*20)
        self.assertGreater(result['mean_reduction'], .1)
        self.assertEqual(result['fcfs']['p95_s'], 28)
        self.assertEqual(result['prompt']['p95_s'], 37)
        self.assertFalse(result['screen'])

    def test_independent_starts_and_strata_charge_full_residual_and_exclude_tool(self):
        fixture = PortablePanel()
        panel = fixture.measure()
        for i, row in enumerate(panel['cases']):
            row['verdict_s'] = 10 if i in (0, 16) else 2
            if i in (0, 16):
                fixture.manifest[i+1]['n'] = row['n'] = row['native']['prompt_n'] = 129
        panel.update(wall_s=71, tool_s=7)  # 40 original + 20 transfer + 7 tool + 4 residual
        plan = dict(issue=89, track='cta-engine', cases=fixture.manifest,
                    spec=dict(long_manifest=fixture.long_manifest))
        hashes = {}

        def freeze(path, label, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps(value).encode()
            path.write_bytes(raw)
            hashes[label] = sha256(raw).hexdigest()

        with TemporaryDirectory() as tmp, patch.object(wave.sources, '_SHA256', hashes):
            root = Path(tmp)
            freeze(root/'plan.json', 'direct_plan', plan)
            for arm in ('A1', 'A2'):
                freeze(root/'comparison'/arm/'panel.json', 'direct_'+arm, panel)
            result = wave.study(root)
            self.assertTrue(result['screen'])
            for name, wall in (('original', 44), ('transfer', 24)):
                group = result['arms']['A1'][name]
                self.assertEqual(group['prompt']['first_verified_s'], 6)
                for schedule in ('fcfs', 'prompt', 'oracle'):
                    self.assertEqual(group[schedule]['wall_s'], wall)
                    self.assertEqual(group[schedule]['p95_s'], wall)

            # Only the long first job now succeeds in A2 transfer. Mean improves,
            # but a later first fix in this one stratum vetoes the entire screen.
            for row in panel['cases'][17:]:
                row.update(verified=False, primary=False, code='format')
            path = root/'comparison'/'A2'/'panel.json'
            freeze(path, 'direct_A2', panel)
            result = wave.study(root)
            self.assertTrue(result['arms']['A1']['transfer']['screen'])
            transfer = result['arms']['A2']['transfer']
            self.assertEqual(transfer['fcfs']['first_verified_s'], 14)
            self.assertEqual(transfer['prompt']['first_verified_s'], 24)
            self.assertFalse(result['screen'])
            path.write_bytes(path.read_bytes()+b'\n')
            with self.assertRaisesRegex(Invalid, 'frozen source drift'):
                wave.study(root)


if __name__ == '__main__':
    unittest.main()

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import deep256_campaign as c
import deep256_campaign_combined as combined
import deep256_campaign_guard as guard
from deep256_panel import Invalid


class Composition(unittest.TestCase):
    def test_micro_and_stopped_results_do_not_compound(self):
        rows = {name: dict(reason='offline only', profile='SOLO', panel='writers') for name in combined.SINGLES}
        rows['avx-prefetch']['reason'] = 'negative microbenchmark'
        rows['cuda-down']['reason'] = 'unsafe window'
        rows['duo'].update(profile='DUO', panel='pairs')
        rows['quad'].update(profile='QUAD', panel='quartets')
        pairs = combined.matrix(rows)
        self.assertEqual(len(pairs), 21)
        self.assertTrue(all(entry['obstacles'] for entry in pairs))
        self.assertIn('different profiles', pairs[-1]['obstacles'])
        self.assertIn('different coding panels', pairs[-1]['obstacles'])
        rows['cpu-overlap']['reason'] = rows['avx-prefetch']['reason'] = None
        self.assertEqual([r['tracks'] for r in combined.matrix(rows) if not r['obstacles']],
                         [['avx-prefetch', 'cpu-overlap']])
        rows.pop('effort')
        with self.assertRaises(Invalid):
            combined.matrix(rows)

    def test_reordered_prefix_or_over_budget_width_invalidates_even_a_resealed_fixture(self):
        pristine = {'effort': {}, 'cpu-overlap': {}, 'mixed-prefix': {'cases': [
            dict(name='seed', pin=33570), dict(name='private-a-1', max_reuse=33800)]},
            'duo': dict(diagnostic=[dict(n=2070)], wave_checks=[2, 3]),
            'quad': dict(diagnostic=[dict(n=2070)], wave_checks=[5, 5])}

        def prepare(run, track, fixtures):
            return copy.deepcopy(pristine[track])

        with (patch.object(combined.effort, 'prepare', prepare), patch.object(combined.prefix, 'prepare', prepare),
              patch.object(combined.overlap, 'prepare', prepare), patch.object(combined.width, 'prepare', prepare)):
            for change in (lambda s: s['mixed-prefix']['cases'].reverse(),
                           lambda s: s['mixed-prefix']['cases'][0].update(pin=30000),
                           lambda s: s['mixed-prefix']['cases'][1].update(max_reuse=33900),
                           lambda s: s['duo']['diagnostic'][0].update(n=131072),
                           lambda s: s['quad']['wave_checks'].pop()):
                bad = copy.deepcopy(pristine)
                change(bad)
                with self.assertRaisesRegex(Invalid, 'drift'):
                    combined._reproduce(bad, None, None)

    def test_duplicate_evidence_or_branch_identity_is_not_independence(self):
        rows = [dict(track=track, issue=i, pr=i+100, head=f'{i+100:040x}', code=f'{i:040x}',
                     evidence=f'{i:064x}') for i, track in enumerate(combined.SINGLES, 1)]
        for field in ('issue', 'pr', 'head', 'code', 'evidence'):
            bad = copy.deepcopy(rows)
            bad[-1][field] = bad[0][field]
            with self.assertRaises(Invalid):
                combined._bindings(bad)

    def test_reviewed_or_partial_remainder_cannot_fall_back_to_offline_sources(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for name in ('paging-review.json', 'remainder.jsonl'):
                path = directory/name
                path.touch()
                with self.assertRaisesRegex(Invalid, 'reviewed remainder required'):
                    combined.audit(None, None, directory, None)
                path.unlink()
                path.symlink_to('missing')
                with self.assertRaisesRegex(Invalid, 'reviewed remainder required'):
                    combined.audit(None, None, directory, None)
                path.unlink()

    def test_stopped_evidence_does_not_reopen_or_complete_a_ledger(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            directory = root/'public-campaign-ABcd1234'
            directory.mkdir(mode=0o700)
            with guard.locked(directory, root, 'boot', init=True) as ledger:
                reserve = ledger.reserve(4, 'cuda-down', 'a'*64)
                with self.assertRaises(Invalid):
                    combined._stop(directory, root)
                with self.assertRaisesRegex(RuntimeError, 'GPU campaign stopped'):
                    ledger.finish(True, 'unsafe')
            path = directory/'ledger.jsonl'
            data = path.read_bytes()
            begin, end = combined._stop(directory, root)
            self.assertEqual(begin, reserve)
            self.assertEqual(end['outcome'], 'unsafe')
            self.assertEqual(path.read_bytes(), data)
            with self.assertRaisesRegex(RuntimeError, 'GPU campaign stopped'):
                with guard.locked(directory, root, 'boot'):
                    self.fail('unexpected authorization')
            records = [json.loads(line) for line in data.splitlines()]
            records[1]['plan'] = 'c'*64
            path.write_text(''.join(json.dumps(row)+'\n' for row in records))
            with self.assertRaises(Invalid):
                combined._stop(directory, root)

    def test_changed_receipt_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root).resolve()/'receipt.json'
            path.write_text('{}')
            path.chmod(0o400)
            with self.assertRaisesRegex(Invalid, 'receipt digest mismatch'):
                combined._sealed(path, '0'*64)
            link = path.with_name('link')
            link.symlink_to(path)
            with self.assertRaises(RuntimeError):
                combined._sealed(link)

    def test_headroom_counts_completion_and_separate_slot_keys(self):
        class Fixtures:
            def needle(self, target, tag):
                return (dict(target=target, key=tag, cache_prompt=False, strata_checkpoint=False, max_tokens=128),
                        tag+' second third')

            def measure(self, body):
                return body['key'], body['target']
        fixtures = Fixtures()
        rows = combined.headroom(fixtures)
        self.assertEqual(len({(r['profile'], r['slot'], r['target']) for r in rows}), 14)
        self.assertEqual(min(r['spare'] for r in rows if r['profile'] == 'QUAD'), 131072-128032-128)
        with patch.object(fixtures, 'measure', return_value=('bad', 262144)):
            with self.assertRaises(Invalid):
                combined.headroom(fixtures)
        with patch.object(fixtures, 'measure', side_effect=lambda body: ('shared', body['target'])):
            with self.assertRaisesRegex(Invalid, 'shared key or prompt'):
                combined.headroom(fixtures)

    @staticmethod
    def arm(seconds):
        def row(name):
            return dict(name=name, finish='stop', verified=True, code='pass', holdout=None,
                        request=name, prompt=name, answer=name, n=100, out=20, cached=0, thought=0,
                        native={}, verdict_s=seconds, queue_s=0, ttft_s=.01, visible_ttft_s=.01, reply_s=seconds*.8)
        return dict(cases=[row(t.name) for t in c.tasks()], tool=dict(row('tool'), finish='tool_calls'),
                    wall_s=22*seconds+.2, tool_s=.2)

    def test_serial_overhead_is_charged_once_and_cannot_mask_missing_work(self):
        arms = [self.arm(1), self.arm(.8), self.arm(1)]
        arms[1]['wall_s'] += .25
        result = combined.compare(arms)
        self.assertAlmostEqual(result['incremental']['ratio'], (22+.2)/(22*.8+.2+.25))
        arms[1]['wall_s'] -= .26
        with self.assertRaisesRegex(Invalid, 'serial costs'):
            combined.compare(arms)

    def test_incremental_win_is_not_a_net_win(self):
        inner = [self.arm(1), self.arm(.8), self.arm(1)]
        result = combined.compare(inner)
        self.assertTrue(result['incremental']['passed'])
        self.assertIsNone(result['net'])
        self.assertFalse(result['passed'])
        result = combined.compare([self.arm(.75), *inner, self.arm(.75)])
        self.assertTrue(result['incremental']['passed'])
        self.assertFalse(result['net']['passed'])
        self.assertFalse(result['passed'])
        result = combined.compare([self.arm(1.2), *inner, self.arm(1.2)])
        self.assertTrue(result['passed'])
        self.assertGreater(result['net']['ratio'], result['incremental']['ratio'])

    def test_pair_cannot_drop_a_control_solve_or_hide_work(self):
        arms = [self.arm(1), self.arm(.8), self.arm(1)]
        arms[1]['cases'][-1].update(verified=False, code='mismatch')
        self.assertFalse(combined.compare(arms, lossless=False)['incremental']['passed'])
        for key in ('request', 'prompt', 'n'):
            bad = copy.deepcopy(arms)
            bad[1]['cases'][0][key] = 'replaced'
            with self.assertRaisesRegex(Invalid, 'unmatched jobs'):
                combined.compare(bad, lossless=False)
        arms[1]['tool_s'] = 0
        with self.assertRaisesRegex(Invalid, 'unmatched jobs'):
            combined.compare(arms)

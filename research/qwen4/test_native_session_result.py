"""CPU-only checks of #205 capture, post-return accounting and sealed replay."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import deep256_panel as panel
import native_inputs
import native_session_result as result
import run_native_parity as parity
import run_native_sessions as controller
import run_native_smoke as smoke
import test_native_session_oracle as oracle_fixture


ORDER = native_inputs.ORDER
ticket = controller.ticket
_GRADE = dict(checks=2, primary=True, holdout=True, verified=True, elapsed_ns=1_000_000_000)
_MISMATCH = dict(left='A1', right='B1', control_request=10, request=10, field='ids', position=1)
_REAL_ORACLE = result.oracle.check


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SessionResultTest(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.run = self.data/'qwen4-trial/optimization/public-205-AAAAAAAA'
        self.run.mkdir(parents=True, mode=0o700)
        self.work = self.run/'comparison'
        self.work.mkdir(mode=0o700)
        self.reference = object()
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.launches = []
        self.grades = 0
        self.grade = _GRADE
        self.stop_at = None
        self.interval = 25.0
        self.offset = 0
        requests = {mode: [{'case': row} for row in range(ticket.NROWS)] for mode in ('A', 'B')}
        specs = {arm: dict(requests=requests[arm[0]]) for arm in ORDER}
        inputs = {}
        for mode, rows in requests.items():
            path = self.run/f'requests-{mode}.json'
            smoke._durable(path, rows)
            inputs[str(path)] = dict(stamp=smoke._stamp(path), sha=_sha(path))
        cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
        self.plan = dict(schema=1, at=100, boot='boot', issue=ticket.ISSUE, track=ticket.TRACK, seconds=ticket.CAP,
                         recovery=guard.RESERVE, minimum_s=ticket.MINIMUM, arm_s=ticket.ARM_SECONDS,
                         run=str(self.run), cfg=cfg, router={'invocation': 'picker'}, inputs=inputs,
                         argv=smoke.worker_args(self.run, cfg), diagnostic=dict(requests=requests, specs=specs),
                         revision='revision', parent=ticket.PARENT, binary_sha256='1'*64, program='test-program')
        self.plan['bindings'] = ticket._arm_bindings(self.plan)
        smoke._durable(self.work/'router-before.json', self.plan['router'])
        smoke._durable(self.run/'plan.json', self.plan)
        smoke._durable(self.run/'attempt.json', {'at': 110})
        self.enterContext(patch.dict(os.environ, {'INFER_DATA_DIR': str(self.data)}))
        self.enterContext(patch.object(parity.isolation, 'paused'))
        self.enterContext(patch.object(parity.native_worker, 'run_worker', self.worker))
        self.enterContext(patch.object(result.parity.native_arm_proof, 'verify', self.verify_worker))
        self.enterContext(patch.object(result.oracle, 'check', self.oracle))
        self.enterContext(patch.object(ticket, 'reference', return_value=self.reference))

    def worker(self, win, binary, argv, digest, count, *, arm):
        self.assertEqual((binary, digest, count), (self.run/'infer-engine', '1'*64, 13))
        self.assertEqual(argv[-5:], ['--requests-file', str(self.run/f'requests-{arm[0]}.json'),
                                     '--guarded', '--session-cache-mib', '512'])
        self.launches.append(arm)
        folder = win.work/arm
        folder.mkdir(mode=0o700)
        for name, mode in result.parity._PROOF.items():
            path = folder/name
            path.write_bytes(b'proof\n')
            path.chmod(mode)
        path = folder/'output.jsonl'
        path.write_bytes(arm.encode())
        path.chmod(0o600)

    def verify_worker(self, folder, binary, argv, digest, boot, *, track):
        self.assertEqual(track, ticket.TRACK)
        arm = folder.name
        first = 120 + 35*ORDER.index(arm)
        return dict(invocation=arm, unit=arm, first=first, last=first+30, bytes=2,
                    load_and_generate_s=self.interval)

    def oracle(self, diagnostic, bundles, reference, *, grade):
        self.assertEqual(diagnostic, self.plan['diagnostic'])
        self.assertIs(reference, self.reference)
        metrics = {}
        for arm, bundle in bundles.items():
            self.assertEqual(bundle, {'output': arm.encode()})
            rows = []
            for i in range(13):
                elapsed = 1_000_000_000 + self.offset
                if i == 10 or (i == 11 and arm[0] == 'A'):
                    elapsed *= 2*int(arm[1])
                elif i == 11:
                    elapsed *= int(arm[1])
                hit = arm[0] == 'B' and i in (0, 1, 3, 11)
                retained = arm[0] == 'B' and i in (0, 1, 2, 3, 4, 10, 11)
                rows.append(dict(first_ns=elapsed//2, elapsed_ns=elapsed,
                                 reused=(960 if i == 11 else 8) if hit else 0,
                                 captured_bytes=128 if arm[0] == 'B' and i in (0, 10) else 0,
                                 restored_bytes=256 if hit else 0, cache_bytes=129 if retained else 0))
            metrics[arm] = dict(rows=rows, elapsed_ns=sum(row['elapsed_ns'] for row in rows))
        difference = dict(_MISMATCH, right=self.stop_at) if self.stop_at in bundles else None
        if grade:
            self.assertEqual(tuple(bundles), ORDER)
            self.assertIsNone(difference)
            self.assertEqual(smoke._sealed(self.run/'handback.json'), self.proof)
            self.grades += 1
        return dict(difference=difference, metrics=dict(arms=metrics), coding=self.grade if grade else None)

    def capture(self):
        win = SimpleNamespace(run=self.run, plan=self.plan, work=self.work, pending_unit=None, budget=lambda *args: None)
        host = SimpleNamespace(_router_closed=lambda: None)
        records = []
        difference = controller._panel(host, win, None, self.reference, records)
        captured = dict(records=records, difference=difference)
        smoke._durable(self.work/'panel.json', captured)
        return captured

    def seal(self, saved):
        path = self.run/'diagnostic.json'
        path.unlink(missing_ok=True)
        smoke._durable(path, saved)
        return _sha(path)

    def finalize(self):
        captured = self.capture()
        smoke._durable(self.run/'handback.json', self.proof)
        return result.finalize(self.run, self.plan, captured, self.proof, self.reference)

    def test_real_oracle_metrics_and_invalid_warm_readback_stop_capture(self):
        fixture = oracle_fixture.SessionOracle()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.reference = fixture.reference
        self.plan['diagnostic'] = fixture.diagnostic
        for mode, requests in fixture.diagnostic['requests'].items():
            path = self.run/f'requests-{mode}.json'
            path.unlink()
            smoke._durable(path, requests)
            self.plan['inputs'][str(path)] = dict(stamp=smoke._stamp(path), sha=_sha(path))
        self.plan['bindings'] = ticket._arm_bindings(self.plan)
        self.enterContext(patch.object(result.oracle, 'check', _REAL_ORACLE))
        bundles = {arm: oracle_fixture._bundle(fixture.rows[arm]) for arm in ORDER}
        observed = result.observe(self.plan, [], bundles, self.reference)
        self.assertIsNone(observed['difference'])
        self.assertIsNone(observed['coding'])
        small, large, charge = oracle_fixture._SMALL, oracle_fixture._LARGE, oracle_fixture._CHARGE
        summary = result._summary(observed['metrics'])
        self.assertEqual(summary['A'], dict(runs=2, requests=26, hits=0, reused_tokens=0,
                                            captured_bytes=0, restored_bytes=0, peak_cache_bytes=0))
        self.assertEqual(summary['B'], dict(runs=2, requests=26, hits=8, reused_tokens=1968,
                                            captured_bytes=2*(small+large),
                                            restored_bytes=4*(3*small+large),
                                            peak_cache_bytes=large+charge))
        rows = observed['metrics']['arms']['B1']['rows']
        self.assertEqual([rows[i]['cache_bytes'] for i in (0, 2, 4, 5, 10, 11, 12)],
                         [small+charge, small+charge, small+charge, 0, large+charge, large+charge, 0])
        self.assertEqual(result._timing(observed['metrics'], _GRADE)['B']['repeat_repair']['samples'], 2)

        fixture.rows['B1'][1]['session']['restored_bytes'] -= 1

        def worker(win, binary, argv, digest, count, *, arm):
            self.worker(win, binary, argv, digest, count, arm=arm)
            (win.work/arm/'output.jsonl').write_bytes(oracle_fixture._bundle(fixture.rows[arm])['output'])

        def verify(folder, binary, argv, digest, boot, *, track):
            proof = self.verify_worker(folder, binary, argv, digest, boot, track=track)
            return dict(proof, bytes=(folder/'output.jsonl').stat().st_size)

        with patch.object(parity.native_worker, 'run_worker', side_effect=worker), \
             patch.object(result.parity.native_arm_proof, 'verify', side_effect=verify), \
             patch.object(result, '_timing') as timing:
            with self.assertRaisesRegex(panel.Invalid, 'invalid native evidence or quality control: B1') as error:
                self.capture()
            self.assertIsInstance(error.exception.__cause__, ValueError)
            timing.assert_not_called()
        self.assertEqual(self.launches, ['A1', 'B1'])
        fixture.grader.assert_not_called()

    def test_scored_rows_price_one_grade_and_replay_without_regrading(self):
        saved = self.finalize()
        self.assertEqual(self.grades, 1)
        self.assertEqual(saved['coding'], _GRADE)
        self.assertEqual((saved['metrics']['A']['hits'], saved['metrics']['B']['hits']), (0, 8))
        self.assertEqual(saved['metrics']['B'], dict(runs=2, requests=26, hits=8, reused_tokens=1968,
                                                    captured_bytes=512, restored_bytes=2048,
                                                    peak_cache_bytes=129))
        timing = saved['timing']
        self.assertEqual(timing['checks_elapsed_ns'], 1_000_000_000)
        self.assertEqual(timing['A']['repeat_repair'], dict(samples=2, median_first_ns=1_500_000_000,
                         median_elapsed_ns=3_000_000_000, median_verified_per_hour=960))
        self.assertEqual(timing['B']['first_repair'], timing['A']['first_repair'])
        self.assertEqual(timing['B']['repeat_repair'], dict(samples=2, median_first_ns=750_000_000,
                         median_elapsed_ns=1_500_000_000, median_verified_per_hour=1500))
        seal = self.seal(saved)
        with patch.object(result.parity, 'handback', return_value=self.proof):
            self.assertEqual(result.replay(self.run, seal), saved)
            self.assertEqual(self.grades, 1)
            self.offset = 1
            with self.assertRaisesRegex(RuntimeError, 'decision replay mismatch'):
                result.replay(self.run, seal)

    def test_replay_rejects_replaced_receipt_capture_and_handback(self):
        saved = self.finalize()
        seal = self.seal(saved)
        with patch.object(result.parity, 'handback', return_value=self.proof):
            for path, error, reason in (
                (self.work/'B1'/'receipt.json', RuntimeError, 'changed native session capture seal'),
                (self.work/'A2'/'output.jsonl', ValueError, 'capture seal mismatch'),
                (self.run/'handback.json', RuntimeError, 'changed session handback'),
            ):
                with self.subTest(file=path.name):
                    original = path.read_bytes()
                    path.chmod(0o600)
                    replacement = b'B1' if path.name == 'output.jsonl' else b'{}\n'
                    path.write_bytes(replacement)
                    path.chmod(0o400)
                    with self.assertRaisesRegex(error, reason):
                        result.replay(self.run, seal)
                    path.chmod(0o600)
                    path.write_bytes(original)
                    path.chmod(0o400)
        self.assertEqual(self.grades, 1)

    def test_replay_validates_saved_grade_even_when_not_verified(self):
        self.grade = dict(_GRADE, verified=False, holdout=False)
        saved = self.finalize()
        self.assertEqual(saved['outcome'], 'coding_failure')
        self.assertFalse(saved['timing'])
        self.assertNotIn('elapsed_ns', result.public(saved)['coding'])
        with patch.object(result.parity, 'handback', return_value=self.proof):
            self.assertEqual(result.replay(self.run, self.seal(saved)), saved)
            for change in (dict(checks=1), dict(verified=True), dict(holdout=0), dict(elapsed_ns=0),
                           dict(elapsed_ns=True), dict(extra='unexpected')):
                with self.subTest(change=change):
                    seal = self.seal(dict(saved, coding=dict(self.grade, **change)))
                    with self.assertRaisesRegex(ValueError, 'invalid session coding verdict|unexpected object fields'):
                        result.replay(self.run, seal)
        self.assertEqual(self.grades, 1)

    def test_first_disagreement_blocks_remaining_arms_and_short_equality(self):
        self.stop_at = 'B1'
        captured = self.capture()
        self.assertEqual(self.launches, ['A1', 'B1'])
        report = result.finalize(self.run, self.plan, captured, dict(self.proof, ledger='rejected'), self.reference)
        self.assertEqual(report['difference'], _MISMATCH)
        self.assertEqual(report['outcome'], 'mismatch')
        self.assertFalse(report['timing'])
        with self.assertRaisesRegex(RuntimeError, 'incomplete session comparison'):
            result.finalize(self.run, self.plan, dict(captured, difference=None), self.proof, self.reference)
        self.stop_at = 'A1'
        with self.assertRaisesRegex(RuntimeError, 'continued after first session difference'):
            result.finalize(self.run, self.plan, captured, self.proof, self.reference)
        self.assertEqual(self.grades, 0)

    def test_host_warning_or_unverified_return_never_scores(self):
        captured = self.capture()
        for change in (dict(clean=False), dict(observer_warning=True), dict(terminal_swap_in=1)):
            with self.subTest(change=change):
                proof = dict(self.proof, host=dict(self.proof['host'], **change))
                report = result.finalize(self.run, self.plan, captured, proof, self.reference)
                self.assertEqual((report['outcome'], report['coding'], report['timing']), ('return_review', None, False))
        report = result.finalize(self.run, self.plan, captured, dict(self.proof, restored=False), self.reference)
        self.assertFalse(report['timing'])
        self.assertEqual(self.grades, 0)

    def test_impossible_worker_timing_stops_the_prefix(self):
        self.interval = 1.0
        with self.assertRaisesRegex(panel.Invalid, 'invalid native evidence or quality control'):
            self.capture()
        self.assertEqual(self.launches, ['A1'])
        self.assertFalse((self.work/'panel.json').exists())
        self.assertEqual(self.grades, 0)

    def test_fresh_replay_rejects_wrong_seal_without_host_import(self):
        self.seal({})
        proc = subprocess.run([sys.executable, '-B', controller.__file__, 'replay', '--run', str(self.run),
                               '--decision-sha256', '0'*64], cwd=self.data,
                              env={'INFER_DATA_DIR': str(self.data)}, capture_output=True, timeout=10)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, b'')
        self.assertIn(b'unrecognized session decision seal', proc.stderr)


if __name__ == '__main__':
    unittest.main()

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import stat
import tempfile
import unittest

from run_trial import GIB, Stop, _arguments, _directory, _fail, _finish, _limits, _reason, _record, _resident


def sample(**changes):
    return dict(limit=23 * GIB, available=8 * GIB, mem_free=GIB, free=16 * GIB,
                current=18 * GIB, peak=19 * GIB, swap=0,
                events={'oom_kill': 0, 'max': 0, 'pswpout': 0},
                host={'pswpin': 100, 'pswpout': 20, 'oom_kill': 1}) | changes


def measured(resources):
    return dict(resources=resources, probe='context', window=4096, seed=173,
                measurements=dict(window=4096, seed=173, solved=True,
                                  retrieval={'wall_s': 2.5}, follow_up={'wall_s': 0.5}))


class Trial(unittest.TestCase):
    def test_refuse_glimmer_only_arms_before_launch(self):
        reference = ['--exe', 'server', '--weights', 'weights', '--run', 'arm',
                     '--target', 'qwen4-iq4-xs']
        for mode, probe in (('dflash', 'panel'), ('dflash', 'omp'), ('plain', 'context'),
                            ('ngram', 'context')):
            errors = StringIO()
            with self.subTest(mode=mode, probe=probe), redirect_stderr(errors), self.assertRaises(SystemExit):
                _arguments(reference + ['--mode', mode, '--probe', probe])
            self.assertIn('require --target glimmer', errors.getvalue())
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            _arguments(reference + ['--mode', 'plain', '--loading', 'dio'])
        self.assertIn('direct I/O', errors.getvalue())

    def test_refuse_omp_cache_on_cold_panels_and_explicit_retrieval(self):
        base = ['--exe', 'server', '--weights', 'weights', '--run', 'arm',
                '--mode', 'ngram', '--omp-cache']
        for probe in ('panel', 'context'):
            errors = StringIO()
            with self.subTest(probe=probe), redirect_stderr(errors), self.assertRaises(SystemExit):
                _arguments(base + ['--probe', probe])
            self.assertIn('--omp-cache requires --probe omp', errors.getvalue())

    def test_refuse_unbounded_or_swappable_cgroup(self):
        with tempfile.TemporaryDirectory() as directory:
            group = Path(directory)
            for memory, swap in [('max', 0), (23 * GIB + 1, 0), (23 * GIB, 1), (23 * GIB, 'max')]:
                (group / 'memory.max').write_text(str(memory))
                (group / 'memory.swap.max').write_text(str(swap))
                with self.subTest(memory=memory, swap=swap), self.assertRaises(Stop):
                    _limits(group)

    def test_keep_worst_samples_through_shutdown(self):
        resources = {}
        _record(resources, sample(available=11 * GIB, current=GIB))
        _record(resources, sample(peak=22 * GIB, mem_free=GIB // 2))
        _record(resources, sample(available=29 * GIB, current=2 * GIB, free=30 * GIB))
        self.assertEqual(resources['max_cgroup_current_bytes'], 18 * GIB)
        self.assertEqual(resources['max_cgroup_peak_bytes'], 22 * GIB)
        self.assertEqual(resources['min_mem_available_bytes'], 8 * GIB)
        self.assertEqual(resources['min_mem_free_bytes'], GIB // 2)
        self.assertEqual(resources['min_disk_free_bytes'], 16 * GIB)
        receipt = measured(resources)
        _finish(receipt)
        self.assertTrue(receipt['timing_valid'])

    def test_unsafe_even_at_admission(self):
        for change in (dict(available=8 * GIB - 1), dict(free=16 * GIB - 1), dict(swap=4096),
                       dict(current=23 * GIB), dict(events={'oom_kill': 1}),
                       dict(events={'pswpin': 1}), dict(events={'swap_fail': 1})):
            with self.subTest(change=change), self.assertRaises(Stop):
                _record({}, sample(**change))

    def test_late_host_read_invalidates_timing_without_losing_quality(self):
        receipt = measured({})
        _record(receipt['resources'], sample())
        _record(receipt['resources'], sample(host=sample()['host'] | {'pswpin': 101}))
        _finish(receipt)
        self.assertFalse(receipt['timing_valid'])
        self.assertEqual(receipt['resources']['host_delta']['pswpin'], 1)
        self.assertTrue(receipt['measurements']['solved'])

    def test_host_pressure_and_counter_reset_stop_immediately(self):
        for change in ({'pswpout': 21}, {'oom_kill': 2}, {'pswpin': 99}):
            resources = {}
            _record(resources, sample())
            with self.subTest(change=change), self.assertRaises(Stop):
                _record(resources, sample(host=sample()['host'] | change))

    def test_functional_budget_combines_directions_and_segments(self):
        pages = (8 << 20) // os.sysconf('SC_PAGE_SIZE')
        resources = {}
        host = sample()['host']
        _record(resources, sample(), functional_only=True)
        host['pswpout'] += pages - 1
        _record(resources, sample(host=host.copy()), functional_only=True)
        host['pswpin'] += 1
        _record(resources, sample(host=host.copy()), functional_only=True, segment='request')
        self.assertEqual(resources['host_paging_bytes'], 8 << 20)
        self.assertEqual(resources['host_segments']['before_ready']['pswpout'], pages - 1)
        self.assertEqual(resources['host_segments']['request'], dict(pswpin=1, pswpout=0, oom_kill=0))
        receipt = measured(resources) | {'functional_only': True}
        self.assertEqual(_finish(receipt), 0)
        self.assertFalse(receipt['timing_valid'])
        host['pswpout'] += 1
        with self.assertRaisesRegex(Stop, 'paging limit'):
            _record(resources, sample(host=host), functional_only=True, segment='shutdown')

    def test_functional_never_qualifies_even_clean_and_requires_completed_probe(self):
        receipt = measured({}) | {'functional_only': True}
        self.assertEqual(_finish(receipt), 0)
        self.assertFalse(receipt['timing_valid'])
        for change in ({'measurements': None}, {'failure': 'timeout'}):
            aborted = receipt | change
            self.assertEqual(_finish(aborted), 1)
            self.assertFalse(aborted['timing_valid'])

    def test_functional_cannot_waive_rollbacks_or_worker_safety(self):
        for key in ('pswpin', 'pswpout'):
            resources = {}
            host = sample()['host']
            _record(resources, sample(), functional_only=True)
            _record(resources, sample(host=host | {key: host[key] + 2}), functional_only=True)
            with self.assertRaisesRegex(Stop, 'counter reset'):
                _record(resources, sample(host=host | {key: host[key] + 1}),
                        functional_only=True, segment='request')
        for change in (dict(swap=1), dict(events={'oom_kill': 1}), dict(available=8 * GIB - 1),
                       dict(free=16 * GIB - 1), dict(host=sample()['host'] | {'oom_kill': 2})):
            resources = {}
            _record(resources, sample(), functional_only=True)
            with self.subTest(change=change), self.assertRaises(Stop):
                _record(resources, sample(**change), functional_only=True)

    def test_private_immutable_run_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / 'arm'
            _directory(root, run)
            self.assertEqual(stat.S_IMODE(run.stat().st_mode), 0o700)
            with self.assertRaises(FileExistsError):
                _directory(root, run)
            link = root / 'redirect'
            link.symlink_to(run)
            with self.assertRaises(ValueError):
                _directory(root, link / 'arm')
            self.assertFalse((run / 'arm').exists())

    def test_resident_peak_and_rss_are_distinct_and_in_bytes(self):
        resources = {}
        _resident(resources, ['Name: server', 'VmHWM: 99 kB', 'VmRSS: 88 kB'], 'before_ready')
        _resident(resources, ['VmRSS: 44 kB', 'VmHWM: 110 kB'], 'after_ready')
        self.assertEqual(resources['before_ready']['max_server_vmrss_bytes'], 88 * 1024)
        self.assertEqual(resources['before_ready']['max_server_vmhwm_bytes'], 99 * 1024)
        self.assertEqual(resources['after_ready']['max_server_vmrss_bytes'], 44 * 1024)
        self.assertEqual(resources['max_server_vmrss_bytes'], 88 * 1024)
        self.assertEqual(resources['max_server_vmhwm_bytes'], 110 * 1024)
        with self.assertRaises(Stop):
            _resident(resources, ['State: Z (zombie)'], 'after_ready')
        self.assertEqual(resources['server_samples'], 2)

    def test_missing_incomplete_and_nonfinite_results_fail_closed(self):
        correct = measured({})['measurements']
        for result in (None, {}, [correct], {'ok': True}, correct | {'follow_up': None},
                       correct | {'retrieval': {'wall_s': True}}, correct | {'window': 32768},
                       correct | {'retrieval': {'wall_s': float('nan')}}):
            receipt = measured({}) | {'measurements': result}
            with self.subTest(result=result):
                _finish(receipt)
                self.assertFalse(receipt['timing_valid'])
                self.assertIsNone(receipt['measurements'])

    def test_original_failure_phase_survives_teardown(self):
        for phase in ('server_start', 'panel', 'omp_wave'):
            receipt = {'resources': {}, '_phase': phase}
            _fail(receipt, 'timeout')
            receipt['_phase'] = 'server_shutdown'
            _fail(receipt, 'server exited')
            _finish(receipt)
            self.assertEqual(receipt['failure'], 'timeout')
            self.assertEqual(receipt['failure_phase'], phase)
            self.assertFalse(receipt['timing_valid'])

    def test_client_failure_does_not_disclose_key(self):
        def client():
            raise RuntimeError('Authorization: Bearer transient')

        try:
            client()
        except RuntimeError as error:
            reason = _reason(error)
        self.assertRegex(reason, r'^RuntimeError at client:\d+$')
        self.assertNotIn('transient', reason)
        receipt = {'resources': {}, 'failure': reason}
        _finish(receipt)
        self.assertFalse(receipt['timing_valid'])

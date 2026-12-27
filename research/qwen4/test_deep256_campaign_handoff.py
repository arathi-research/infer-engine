import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
try:
    import deep256_campaign_handoff as handoff
    from deep256_campaign_guard import CAPS, digest
finally:
    sys.path.pop(0)


class Handoff(unittest.TestCase):
    boot = 'one boot'
    issue = 29
    phases = ('phase0_control', 'phase0_split', 'phase2')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve() / 'public-29-B51c70D1'
        self.work = self.run / 'comparison'
        self.directory = self.run.parent / 'public-campaign-B51c70D1'
        self.directory.mkdir(mode=0o700)
        self.trace = self.directory/'cuda-stop.log'
        self.driver = str(self.run.parent/'deep256_campaign_device.py')
        self.write_trace()
        self.run.mkdir(mode=0o700)
        self.work.mkdir(mode=0o700)
        before = self.owner('stock.service', 1)
        after = self.owner('stock.service', 2)
        self.save('before.json', before)
        self.save('restored.json', after)
        self.save('verified.json', dict(owner=after, restarted=True, idle=True))
        self.save('router-before.json', self.owner('router.service', 3))
        self.save('router-after.json', self.owner('router.service', 4))
        self.save('../ledger.jsonl', [dict(event='restored', owner=after)])
        self.save('release.jsonl', [dict(owner=before, stopped=101.75)] + [
            dict(count=i, drained=True, unit=self.inactive(), gpu=[], sockets=[],
                 memory=self.memory(101 + i), paging=dict(warning=False, violations=[]))
            for i in range(1, 11)])
        probes = {name: self.probe(name, index) for index, name in enumerate(self.phases)}
        spec = dict(profile='SOLO', order=self.phases, serving=False, probes=probes,
                    symbols={'old': 'baseline', 'multi': 'grouped'}, properties={'MemorySwapMax': '0'})
        self.save('phase0.json', dict(passed=True, symbols=spec['symbols']))
        plan = dict(run=str(self.run), issue=self.issue, track='cuda-down', seconds=CAPS['cuda-down'],
                    campaign=str(self.directory), inputs={self.driver: {'sha': handoff.LEGACY_DEVICE}},
                    paging=handoff.paging.POLICY_DIGEST, profile='SOLO', cfg={'model_name': 'qwen4-strata-256k'},
                    spec=spec)
        self.save('../plan.json', plan)
        self.reservation = dict(event='reserve', track='cuda-down', issue=self.issue, at=500.0, boot=self.boot,
                                plan=digest(plan), prev='a' * 64, seconds=CAPS['cuda-down'])
        self.finish = dict(event='finish', track='cuda-down', issue=self.issue, at=560.0, boot=self.boot,
                           restored=True, outcome='unsafe', elapsed=60.0, prev=digest(self.reservation))
        self.save('paging.json', dict(baseline=self.counters(100), last=self.counters(160, inbound=2),
                                     samples=60, max_elapsed_ns=1_000_000_000, max_gap_ns=3_000_000_000,
                                     policy_id=handoff.paging.POLICY_ID, policy_digest=handoff.paging.POLICY_DIGEST,
                                     page_size=4096, peak_interval_bytes=8192, peak_window_bytes=8192,
                                     warning=True, warning_intervals=1, swap_in_pages=2, swap_out_pages=0,
                                     violations=[]))

    def write_trace(self, *, when=557, error='paging during CUDA diagnostic'):
        witness = dict(target='qwen4-strata-256k', owner=dict(boot_id=self.boot), observer=dict(boot_id=self.boot),
                       passed=True, errors=[], monotonic=when)
        self.trace.unlink(missing_ok=True)
        self.trace.write_text('\n'.join([json.dumps(witness), '    raw = _probe(win, ORDER[2], validate)',
                                        f'  File "{self.driver}", line 178, in _probe', 'deep256_host.Blocked: '+error,
                                        'RuntimeError: unsafe return or overrun: GPU campaign stopped']))
        self.trace.chmod(0o400)

    def test_bad_exit_or_a_different_window_cannot_be_reviewed_as_late_paging(self):
        self.write_trace(error='unsuccessful or trailing CUDA output')
        with self.assertRaisesRegex(RuntimeError, 'clean CUDA exit'):
            self.verify()
        self.write_trace(when=561)
        with self.assertRaisesRegex(RuntimeError, 'unrelated supervisor'):
            self.verify()
        self.trace.unlink()
        with self.assertRaisesRegex(RuntimeError, 'missing or malformed'):
            self.verify()

    def test_follow_on_must_start_on_previously_verified_stock(self):
        previous = self.load('restored.json')
        current = self.owner('stock.service', 9)
        next_run = self.directory.parent/'public-30-ABCdef83'
        next_run.mkdir(mode=0o700)
        self.work = next_run/'comparison'
        self.work.mkdir(mode=0o700)
        plan = dict(issue=30, track='effort', campaign=str(self.directory), run=str(next_run))
        self.save('../plan.json', plan)
        self.save('before.json', previous)
        self.save('restored.json', current)
        self.save('verified.json', dict(owner=current, idle=True, restarted=True))
        rows = [dict(boot=self.boot, run=self.run.name), dict(issue=30, track='effort', plan=digest(plan)),
                dict(restored=True)]
        (self.directory/'remainder.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.assertEqual(handoff.predecessor(self.directory), current)
        self.save('before.json', self.owner('stock.service', 22))
        with self.assertRaisesRegex(RuntimeError, 'generation drift'):
            handoff.predecessor(self.directory)

    def test_policy_must_follow_verified_stability_generation_not_the_old_remainder(self):
        previous = self.load('restored.json')
        current = self.owner('stock.service', 10)
        next_run = self.directory.parent/'public-31-abcde123'
        next_run.mkdir(mode=0o700)
        self.work = next_run/'comparison'
        self.work.mkdir(mode=0o700)
        plan = dict(issue=31, track='mtp-stability', campaign=str(self.directory), run=str(next_run))
        self.save('../plan.json', plan)
        self.save('before.json', previous)
        self.save('restored.json', current)
        self.save('verified.json', dict(owner=current, idle=True, restarted=True))
        (self.directory/'remainder.jsonl').write_text(json.dumps(dict(boot=self.boot, run=self.run.name))+'\n')
        journal = self.directory/'mtp-stability.jsonl'
        rows = [dict(issue=31, track=plan['track'], plan=digest(plan)),
                dict(track=plan['track'], outcome='rejected', restored=True)]
        journal.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        journal.chmod(0o600)
        self.assertEqual(handoff.predecessor(self.directory), previous)
        self.assertEqual(handoff.predecessor(self.directory, history=(plan['track'],)), current)
        self.save('verified.json', dict(owner=previous, idle=True, restarted=True))
        with self.assertRaisesRegex(RuntimeError, 'unverified'):
            handoff.predecessor(self.directory, history=(plan['track'],))

    def save(self, name, value):
        path = self.work / name
        if path.exists():
            path.chmod(0o600)
        if path.suffix == '.jsonl':
            path.write_text(''.join(json.dumps(row) + '\n' for row in value))
        elif path.suffix == '.log':
            path.write_bytes(value)
        else:
            path.write_text(json.dumps(value) + '\n')
        path.chmod(0o600 if path.suffix in ('.jsonl', '.log') else 0o400)

    def load(self, name):
        lines = (self.work / name).read_text()
        if name.endswith('.jsonl'):
            return [json.loads(row) for row in lines.splitlines()]
        return json.loads(lines)

    def counters(self, at, inbound=0):
        return dict(boot=self.boot, end_ns=int(at * 1_000_000_000), pswpin=20 + inbound, pswpout=30, oom_kill=1)

    def memory(self, at, inbound=0):
        row = self.counters(at, inbound)
        del row['boot']
        return dict(row, gpu_free_mib=8192, mem_available_bytes=54 << 30)

    def owner(self, unit, seed):
        return dict(unit=unit, group='/test/' + unit, invocation=f'{seed:032x}', inode=1000 + seed, boot=self.boot)

    @staticmethod
    def inactive():
        return dict(ActiveState='inactive', MainPID='0', ControlGroup='', InvocationID='')

    def probe(self, name, index):
        folder = self.work / name
        folder.mkdir(mode=0o700)
        owner = self.owner(f'deep256-{index:020x}.service', 10 + index)
        pid = 123 + index
        first = 112 + index * 14
        self.save(name + '/owner.json', dict(owner=owner, identity=dict(boot_id=self.boot, pid=pid, starttime=100)))
        argv = ['env', '-i', 'probe', name]
        self.save(name + '/request.json', dict(before=self.memory(first), command=[
            'systemd-run', '--user', '--quiet', '--collect', '--wait', '--pipe', '--unit=' + owner['unit'],
            '--working-directory=' + str(folder), '--property=MemorySwapMax=0', *argv]))
        cg = {k: owner[k] for k in ('group', 'invocation', 'inode')}
        cg.update({'status': 'observed', 'populated': 1, 'memory.swap.max': '0', 'memory.swap.current': 0,
                   'memory.stat': {'pswpin': 0, 'pswpout': 0}, 'memory.events': {'oom': 0, 'oom_kill': 0}})
        self.save(name + '/safety.jsonl', [
            dict(phase=phase, memory=self.memory(first + (i + 1) / 4), cg=cg, pids=[] if phase == 'R' else [pid])
            for i, phase in enumerate(('R', 'G', 'D'))])
        cg = dict(status='gone', group=owner['group'], invocation=owner['invocation'])
        self.save(name + '/release.jsonl', [
            dict(count=i, memory=self.memory(first + i, 2 if name == 'phase2' and i >= 8 else 0),
                 cg=cg, unit=self.inactive()) for i in range(1, 11)])
        self.save(name + '/device.log', b'')
        if name != 'phase2':
            self.save(name + '/receipt.json', dict(rc=0, bytes=123, elapsed_s=10.25, after=self.memory(first + 10.25)))
        return dict(argv=argv, cwd=str(folder), stdout_max_bytes=1024)

    def verify(self):
        return handoff.verify(self.run, self.reservation, self.finish, self.boot)

    def test_warning_after_proven_exit_yields_stable_read_only_binding(self):
        reservation, finish = self.reservation.copy(), self.finish.copy()
        binding = self.verify()
        self.assertRegex(binding, r'^[0-9a-f]{64}$')
        self.assertEqual(binding, self.verify())
        # The input charge and unsafe outcome stand; this does not add a result file.
        self.assertEqual((self.reservation, self.finish), (reservation, finish))
        self.assertFalse((self.run / 'decision.json').exists())
        self.assertFalse((self.work / 'events.jsonl').exists())
        rows = self.load('phase2/release.jsonl')
        rows[0]['memory']['gpu_free_mib'] += 1
        self.save('phase2/release.jsonl', rows)
        self.assertNotEqual(binding, self.verify())

    def test_inbound_while_active_or_unproven_exit_is_unsafe(self):
        for path, index in (('phase0_split/safety.jsonl', 1), ('phase2/safety.jsonl', 2),
                            ('phase2/release.jsonl', 0)):
            with self.subTest(path=path):
                rows = self.load(path)
                rows[index]['memory']['pswpin'] += 1
                self.save(path, rows)
                with self.assertRaisesRegex(RuntimeError, 'before proven CUDA exit'):
                    self.verify()
                rows[index]['memory']['pswpin'] -= 1
                self.save(path, rows)

    def test_late_counter_reset_outbound_and_oom_are_unsafe(self):
        path = 'phase2/release.jsonl'
        rows = self.load(path)
        for key, delta in (('pswpin', -1), ('pswpout', 1), ('oom_kill', 1)):
            with self.subTest(counter=key):
                rows[8]['memory'][key] += delta
                self.save(path, rows)
                with self.assertRaisesRegex(RuntimeError, 'unsafe counter change'):
                    self.verify()
                rows[8]['memory'][key] -= delta

    def test_release_requires_all_ten_attributed_inactive_samples(self):
        path = 'phase2/release.jsonl'
        rows = self.load(path)
        self.save(path, rows[:-1])
        with self.assertRaisesRegex(RuntimeError, 'release not proven'):
            self.verify()
        rows[0]['cg']['invocation'] = 'f' * 32
        self.save(path, rows)
        with self.assertRaisesRegex(RuntimeError, 'unclean CUDA release'):
            self.verify()

    def test_gaps_and_worker_activity_fail_even_with_safe_host_totals(self):
        path = 'paging.json'
        summary = self.load(path)
        summary['max_elapsed_ns'] = 3_000_000_000
        self.save(path, summary)
        with self.assertRaisesRegex(RuntimeError, 'sampling gap'):
            self.verify()
        summary['max_elapsed_ns'] = 1_000_000_000
        self.save(path, summary)
        path = 'phase0_control/safety.jsonl'
        rows = self.load(path)
        rows[2]['cg']['memory.events']['oom'] = 1
        self.save(path, rows)
        with self.assertRaisesRegex(RuntimeError, 'cgroup swap, OOM'):
            self.verify()
        rows[2]['cg']['memory.events']['oom'] = 0
        rows[2]['cg']['memory.swap.max'] = 'max'
        self.save(path, rows)
        with self.assertRaisesRegex(RuntimeError, 'cgroup swap, OOM'):
            self.verify()

    def test_probe_must_observe_all_three_markers_and_the_bound_pid(self):
        path = 'phase2/safety.jsonl'
        rows = self.load(path)
        self.save(path, rows[:2])
        with self.assertRaisesRegex(RuntimeError, 'checkpoint sequence'):
            self.verify()
        rows[1]['pids'] = [123]
        self.save(path, rows)
        with self.assertRaisesRegex(RuntimeError, 'unclean CUDA checkpoint'):
            self.verify()

    def test_no_accepted_result_even_if_a_dangling_link(self):
        self.save('device.json', {'passed': True})
        with self.assertRaisesRegex(RuntimeError, 'accepted timing'):
            self.verify()
        (self.work / 'device.json').unlink()
        (self.work / 'events.jsonl').symlink_to('missing')
        with self.assertRaisesRegex(RuntimeError, 'accepted timing'):
            self.verify()

    def test_recorded_restart_is_not_a_verified_handback(self):
        (self.work/'verified.json').unlink()
        evidence = handoff._Evidence(self.run)
        before, after = handoff._restart(evidence, self.boot)
        self.assertNotEqual(before['invocation'], after['invocation'])
        with self.assertRaises(FileNotFoundError):
            handoff._restored(evidence, self.boot)
        self.save('verified.json', dict(owner=before, idle=True, restarted=True))
        with self.assertRaisesRegex(RuntimeError, 'stock restoration not verified'):
            handoff._restored(evidence, self.boot)

    def test_previous_stock_generation_and_mismatched_reservation_fail(self):
        before = self.load('before.json')
        self.save('restored.json', before)
        self.save('verified.json', dict(owner=before, restarted=True, idle=True))
        with self.assertRaisesRegex(RuntimeError, 'stock restoration not verified'):
            self.verify()
        plan = self.load('../plan.json')
        plan['seconds'] += 1
        self.save('../plan.json', plan)
        with self.assertRaisesRegex(RuntimeError, 'wrong stopped CUDA reservation'):
            self.verify()


if __name__ == '__main__':
    unittest.main()

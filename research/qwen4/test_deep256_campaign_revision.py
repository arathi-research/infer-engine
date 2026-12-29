"""Portable revision ticket and stock-only launch checks; no host or tokenizer."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign as campaign
import deep256_campaign_revision as driver
import deep256_panel as p


class Fixtures:
    def measure(self, body):
        return p.digest(['render', body]), 128 * len(body['messages'])


class RevisionDriver(unittest.TestCase):
    def setUp(self):
        run = Path('/archive/public-113-12345678')
        stock = dict(exe='/stock', extra_env={}, model_name=driver.Profile.SOLO.model, parallel=1,
                     auto_strata_prefix=False, mtp=True, drafting='mtp', host='127.0.0.1', port=8080,
                     args=['--kv', 'k8v4', '--spec', '4', '--spec-min-p', '0.5', '--max-context', '262144',
                           '--vram-reserve-mib', '2048', '--pool-workers', '13', '--mtp', 'draft'])
        pin = driver.down.PINS['helpfix']
        self.grant = dict(predecessor=dict(boot='same', invocation='original'), build_sha256='a'*64)
        self.ticket = str(driver.lease.ticket(run, driver.build))
        self.source = '/original/research/qwen4/deep256_campaign_revision.py'
        self.sandbox = '/original/scripts/quality_sandbox.py'
        self.manifest = dict(engine_sha256=pin, control=driver.power.manifest(p.HERE),
                             source_sha256={Path(self.source).name: 'b'*64},
                             grader_sha256=dict(check='e'*64, sandbox='f'*64))
        for binding in (patch.object(driver.build, 'manifest', return_value=(self.manifest, 'a'*64)),
                        patch.object(driver.lease, 'permit', return_value=self.grant),
                        patch.object(driver.down, '_digest', return_value='c'*64)):
            binding.start()
            self.addCleanup(binding.stop)
        fixtures = Fixtures()
        spec = driver.prepare(stock, run, fixtures)
        argv = driver.Profile.SOLO.argv(stock)
        inputs = {stock['exe']: dict(sha=pin), self.ticket: dict(sha='c'*64), self.source: dict(sha='b'*64),
                  self.sandbox: dict(sha='f'*64), '/original/research/qwen4/repair_checks/check.py': dict(sha='e'*64),
                  str(run/driver.build.TRACK/'build.json'): dict(sha='a'*64)}
        self.plan = dict(run=str(run), campaign=str(run), track='revision-panel', issue=113, seconds=780,
                         recovery=180, seed=173, profile='SOLO', predecessor=self.grant['predecessor'].copy(),
                         cfg=stock, trial=deepcopy(stock), spec=spec, cases=campaign.manifest(fixtures),
                         minimum_s=420, arm_s=200, argv=argv, stock_argv=argv.copy(), binary=pin, inputs=inputs)

    def test_rejects_replaced_grant_owner_source_or_build(self):
        driver.verify(self.plan)
        for key in (self.ticket, self.source, self.sandbox, '/stock'):
            changed = deepcopy(self.plan)
            changed['inputs'][key]['sha'] = 'd'*64
            with self.assertRaises(p.Invalid):
                driver.verify(changed)
        with patch.dict(self.grant, build_sha256='e'*64), self.assertRaises(p.Invalid):
            driver.verify(self.plan)
        self.plan['predecessor']['invocation'] = 'other'
        with self.assertRaises(p.Invalid):
            driver.verify(self.plan)

    def test_rejects_changed_controls_or_rehashed_roster(self):
        with patch.dict(self.manifest['control'], plan_sha256='d'*64), self.assertRaises(p.Invalid):
            driver.verify(self.plan)
        spec = self.plan['spec']
        spec['bindings']['fulfillment'].reverse()
        spec['bindings_sha256'] = driver.guard.digest(spec['bindings'])
        with self.assertRaises(p.Invalid):
            driver.verify(self.plan)

    def test_no_trial_or_schedule_override(self):
        for mutate in (lambda plan: plan['trial'].update(exe='/candidate'),
                       lambda plan: plan['spec'].update(trial=plan['cfg']),
                       lambda plan: plan['spec']['order'].reverse(),
                       lambda plan: plan['spec'].update(remaining_s=[400, 0]),
                       lambda plan: plan['argv'].append('--batch'),
                       lambda plan: plan.update(recovery=0)):
            changed = deepcopy(self.plan)
            mutate(changed)
            with self.assertRaises(p.Invalid):
                driver.verify(changed)

    def test_only_exact_stock_workers_on_both_starts(self):
        stock = self.plan['cfg']
        for label in ('S1', 'S2'):
            self.assertEqual(driver.arm_digest(self.plan, label, stock), driver.down.PINS['helpfix'])
        for label, cfg in (('B1', stock), ('S1', dict(stock, exe='/candidate')),
                           ('S2', dict(stock, extra_env={'STRATA_SPEC_FIXED': '1'})),
                           ('S2', dict(stock, args=stock['args']+['--batch']))):
            with self.assertRaises(p.Invalid):
                driver.arm_digest(self.plan, label, cfg)
        self.plan['binary'] = self.plan['inputs']['/stock']['sha'] = 'd'*64
        with self.assertRaises(p.Invalid):
            driver.arm_digest(self.plan, 'S1', stock)


class PhaseFences(unittest.TestCase):
    def test_rejected_window_keeps_phase_order_and_cleanup_even_if_final_write_fails(self):
        events = []
        stock = 'picker-local.service'

        def append(path, *, phase, sample):
            events.append((phase, sample))
            if phase == 'returned':
                raise OSError('unavailable')

        @contextmanager
        def suspend(*args, **kwargs):
            events.append('paused')
            try:
                yield
            finally:
                events.append('resumed')

        def arm(label, cfg, measure, validate):
            win.pending_unit = label+'.service'
            saved = measure(None, None, None, None, None)
            win.pending_unit = None
            return saved

        def measure(*args, label, **kwargs):
            events.append(label)
            return dict(rows=[])

        def reject(compare):
            compare(win)
            raise p.Invalid('late paging')

        host = SimpleNamespace(append=append, _router_closed=lambda: None)
        with TemporaryDirectory() as root, patch.dict(sys.modules, deep256_host=host), \
                patch.object(driver.isolation, 'suspend', suspend), patch.object(driver.isolation, 'paused'), \
                patch.object(driver.fences, 'sample', lambda unit: unit), patch.object(driver.guard, 'owned'), \
                patch.object(driver.panel, 'measure', measure), patch.object(driver.audit, 'native'), \
                patch.object(driver.lease, 'decision') as decision, patch('sys.stderr'):
            plan = dict(cfg={}, cases=[], spec=dict(bindings={}, remaining_s=[400, 200]))
            win = SimpleNamespace(run=Path(root), work=Path(root), plan=plan, execute=reject,
                                  arm=arm, budget=lambda seconds: None)
            for label in ('S1', 'S2'):
                (win.work/label).mkdir()
                (win.work/label/'engine.log').touch()
            with self.assertRaisesRegex(p.Invalid, 'late paging'):
                driver.execute(win, None, None)
            with self.assertRaises(FileExistsError):
                driver.execute(win, None, None)
            decision.assert_not_called()
        self.assertEqual(events, [
            'paused', ('stock', stock), ('drained', stock),
            ('S1-ready', 'S1.service'), 'S1', ('S1-graded', 'S1.service'), ('S1-released', stock),
            ('S2-ready', 'S2.service'), 'S2', ('S2-graded', 'S2.service'), ('S2-released', stock),
            ('returned', stock), 'resumed'])

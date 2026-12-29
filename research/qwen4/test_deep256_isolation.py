"""No systemd or hardware access. Exercise cleanup and the sealed isolation boundary."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import deep256_isolation as iso
from deep256_panel import Invalid


def owner(unit, index):
    return dict(unit=unit, group='/example/'+unit, invocation=f'{index:032x}', inode=index)


def collectors(first):
    return {name: owner(name, first+i) for i, name in enumerate(iso.POLLERS)}


class Isolation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run = self.root/'public-83-A1b2C3d4'
        self.stage = self.run/'pool-isolated'
        self.stage.mkdir(parents=True)
        self.worker = dict(owner('worker.service', 1), boot='boot')
        self.receipts = {
            self.root/iso.POOL_TICKET: dict(run=str(self.run), owner=self.worker, build='digest', at=51),
            self.stage/'pool-return.json': dict(at=90, owner=self.worker),
            self.stage/'router-before.json': owner('infer-context-router.service', 2),
            self.stage/'router-closed.json': dict(at=111),
            self.stage/'router-after.json': owner('infer-context-router.service', 3),
            self.stage/'pollers.json': dict(start=50, end=91, before=collectors(4), after=collectors(6)),
        }

    def seal(self):
        for path, obj in self.receipts.items():
            path.unlink(missing_ok=True)
            path.write_text(json.dumps(obj))
            path.chmod(0o400)

    def test_partial_coverage_wrong_worker_or_stale_listener_is_not_replayable(self):
        self.seal()
        original = iso.pool_proof(self.stage, 'digest')
        for key, changes in [('pollers.json', dict(start=52)), ('pollers.json', dict(end=89)),
                             ('pollers.json', dict(after=collectors(4))),
                             ('router-after.json', owner('infer-context-router.service', 2)),
                             ('pool-return.json', dict(owner=dict(self.worker, boot='new'))),
                             ('pool-return.json', dict(owner=dict(self.worker, invocation='0'*32))),
                             ('pool-return.json', dict(at=250))]:
            with self.subTest(key=key), patch.dict(self.receipts[self.stage/key], changes):
                self.seal()
                with self.assertRaises(Invalid):
                    iso.pool_proof(self.stage, 'digest')
        self.receipts[self.stage/'router-closed.json']['at'] += 1
        self.seal()
        self.assertNotEqual(original, iso.pool_proof(self.stage, 'digest'))

    def test_spent_ticket_survives_an_interrupted_cpu_probe(self):
        h = Mock(D=self.root, hr=Mock(spec=['assert_switch_lease']))
        self.run.chmod(0o700)
        h._private_router.return_value = nullcontext()
        with patch.object(iso, 'paused'), self.assertRaises(KeyboardInterrupt), \
             iso.pool_window(h, self.stage, 'digest', self.worker):
            raise KeyboardInterrupt
        with patch.object(iso, 'paused'), self.assertRaises(FileExistsError), \
             iso.pool_window(h, self.stage, 'digest', self.worker):
            self.fail('interrupted ticket reused')

    def test_abort_restores_only_the_two_readers_and_disarms_after_restart(self):
        h = Mock()
        h.guard.locks.return_value = nullcontext()
        h.rt.unit_info.side_effect = lambda name: dict(ActiveState='active' if armed else 'inactive', SubState='waiting')
        armed, active = False, set(iso.POLLERS)
        def arm(args, timeout):
            nonlocal armed
            armed = True
        def service(action, *names, **kwargs):
            nonlocal armed
            if names[0].endswith('.timer'):
                self.assertEqual(active, set(iso.POLLERS))
                armed = False
            else:
                self.assertTrue(armed)
                (active.update if action == 'start' else active.difference_update)(names)
        h.rt.command.side_effect = arm
        h.rt.systemctl.side_effect = service
        h.guard.units.return_value = {k: dict(LoadState='loaded', ActiveState='inactive', SubState='dead',
                                              MainPID='0', ControlGroup='') for k in iso.POLLERS}
        with patch.object(iso.guard, 'Lane'), patch.object(iso, '_running', side_effect=[collectors(4), collectors(6)]), \
             self.assertRaises(KeyboardInterrupt), iso.suspend(h, self.run, self.stage, track=iso.guard.REVISION):
            self.assertEqual(active, set())
            raise KeyboardInterrupt
        self.assertEqual(active, set(iso.POLLERS))
        self.assertFalse(armed)
        self.assertFalse((self.stage/'pollers.json').exists())
        h.save.assert_called_once()
        path, receipt = h.save.call_args.args
        self.assertEqual(path, self.stage/'pollers-return.json')
        self.assertEqual((receipt['before'], receipt['after']), (collectors(4), collectors(6)))
        self.assertNotIn('end', receipt)

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as g
from deep256_campaign_profile import Profile
import deep256_agent_clients as clients


class Private(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root/'public-campaign-abc12DEF'
        self.folder.mkdir(mode=0o700)
        self.run = self.root/'public-19-01234abc'
        self.run.mkdir(mode=0o700)
        self.start = patch.object(g, 'clock', return_value=100)
        self.clock = self.start.start()
        self.addCleanup(self.start.stop)

    def lock(self, **kw):
        return g.locked(self.folder, self.root, 'boot', **kw)

    def test_strict_paths(self):
        g.private(self.run, self.root, 19)
        for issue in (-19, 0, 1, True, None):
            with self.assertRaises(RuntimeError):
                g.private(self.run, self.root, issue)
        link = self.root/'public-19-01234def'
        link.symlink_to(self.run)
        with self.assertRaises(RuntimeError):
            g.private(link, self.root, 19)
        with patch.object(os, 'getuid', return_value=0), self.assertRaises(RuntimeError):
            g.private(self.run, self.root, 19)
        self.run.chmod(0o750)
        with self.assertRaises(RuntimeError):
            g.private(self.run, self.root, 19)

    def test_exclusive_single_use_reconciliation(self):
        with self.lock(init=True) as ledger:
            with self.assertRaises(BlockingIOError), self.lock():
                self.fail('double reservation')
            ledger.reserve(19, 'duo', 'a'*64)
            self.clock.return_value += 95.25
            ledger.finish(True, 'rejected')
        with self.lock() as ledger:
            self.assertEqual(ledger.used, 95.25)
            for i, t in [(19, 'quad'), (20, 'duo')]:
                with self.assertRaises(RuntimeError):
                    ledger.reserve(i, t, 'c'*64)
            ledger.used = g.TOTAL - 599
            with self.assertRaises(RuntimeError):
                ledger.reserve(22, 'quad', 'd'*64)
        with self.assertRaises(RuntimeError), self.lock(init=True):
            self.fail('budget reset')
        with self.assertRaises(RuntimeError), g.locked(self.folder, self.root, 'other'):
            self.fail('boot drift')
        self.clock.return_value = 110
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('clock rollback')
        self.clock.return_value = 100+g.LIFETIME-599
        with self.lock() as ledger, self.assertRaises(RuntimeError):
            ledger.reserve(22, 'quad', 'd'*64)

    def test_interruption_blocks_next_trial(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
        with self.assertRaisesRegex(RuntimeError, 'unresolved'), self.lock():
            self.fail('unresolved')

    def test_overrun_is_permanent(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
            self.clock.return_value += 600.01
            with self.assertRaisesRegex(RuntimeError, 'overrun'):
                ledger.finish(True, 'completed')
        with self.assertRaisesRegex(RuntimeError, 'overrun'), self.lock():
            self.fail('overrun ignored')

    def test_unsafe_return_is_permanent(self):
        with self.lock(init=True) as ledger:
            ledger.reserve(19, 'quad', 'b'*64)
            with self.assertRaises(RuntimeError):
                ledger.finish(False, 'unsafe')
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('unknown return ignored')

    def test_missing_and_corrupt_state(self):
        with self.assertRaises(FileNotFoundError), self.lock():
            self.fail('missing budget')
        with self.lock(init=True):
            pass
        path = self.folder/'ledger.jsonl'
        path.write_text(path.read_text().replace('5400', '5401'))
        with self.assertRaises(RuntimeError), self.lock():
            self.fail('altered budget')

    def test_no_default_claim_no_foreign_clear(self):
        path = self.root/'lane'
        def update(mutate):
            doc = json.loads(path.read_text())
            mutate(doc)
            path.write_text(json.dumps(doc))
        coord = SimpleNamespace(COORD_PATH=path, update=update, utcnow=lambda: 'now')
        lane = g.Lane(coord, self.run, 'stock')
        with self.assertRaises(FileNotFoundError):
            lane.transition('claim')
        path.touch(mode=0o600)
        for bad in ('{', '{}', '{"schema_version":1,"gpu_lane":{}}'):
            path.write_text(bad)
            with self.assertRaises((ValueError, KeyError, RuntimeError)):
                lane.transition('claim')
        idle = dict(owner='old', state='idle', current_run_id=None, updated_at='before', active_arm='stock')
        def store(**values):
            path.write_text(json.dumps(dict(schema_version=1, gpu_lane=dict(idle, **values))))
        store(current_run_id='unresolved')
        with self.assertRaises(RuntimeError):
            lane.transition('claim')
        store()
        lane.transition('claim')
        lane.transition('arm', 'candidate')
        lane.transition('idle')
        lane.check(idle=True)
        self.assertEqual(json.loads(path.read_text())['gpu_lane']['active_arm'], 'stock')
        store(owner='other', state='running', current_run_id=self.run.name)
        for event in ('blocked', 'idle', 'claim', 'arm'):
            with self.assertRaises(RuntimeError):
                lane.transition(event)
        self.assertEqual(json.loads(path.read_text())['gpu_lane']['owner'], 'other')


class Topology(unittest.TestCase):
    def test_strict_ids_busy_and_width(self):
        slots = [dict(id=i, is_processing=True, n_ctx=131072) for i in range(4)]
        self.assertEqual(Profile.QUAD.slots(slots), list(range(4)))
        for rows in (slots[:2], slots+slots, [slots[0]]*4, [dict(slots[0], id=False), *slots[1:]],
                     [dict(slots[0], is_processing=1), *slots[1:]], [dict(slots[0], n_ctx=32768), *slots[1:]]):
            with self.assertRaises(RuntimeError):
                Profile.QUAD.slots(rows)
        ports = frozenset(range(10001, 10005))
        text = '\n'.join('ESTAB 0 0 127.0.0.1:8080 127.0.0.1:'+str(p) for p in ports)
        clients.check(text, ports, profile=Profile.QUAD)
        for profile in (None, Profile.SOLO, Profile.DUO):
            with self.assertRaises(RuntimeError):
                clients.check(text, ports, profile=profile)
        with self.assertRaises(RuntimeError):
            clients.check(text+'\n'+text, ports, profile=Profile.QUAD)
        with self.assertRaises(RuntimeError):
            clients.check(text.replace('10001', '10009'), ports, profile=Profile.QUAD)

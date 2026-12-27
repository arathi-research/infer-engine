from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
from deep256_panel import Invalid
import test_deep256_campaign_policy as recipes


class TraceIdentity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        stage = self.run/guard.TRACE
        stage.mkdir(mode=0o700)
        fixture = recipes.Plan()
        fixture.setUp()
        self.stock = fixture.stock
        self.binary = stage/'strata'
        self.binary.write_bytes(b'only this instrumented program')
        self.binary.chmod(0o500)
        source = stage/'generate.cpp'
        source.write_bytes(b'source')
        source.chmod(0o400)
        pin = self.run/'private.sha256'
        self.hash = trace.down._digest(self.binary)
        pin.write_text(self.hash+'\n')
        pinned = patch.object(trace, 'PIN', pin)
        pinned.start()
        self.addCleanup(pinned.stop)
        self.path = stage/'build.json'
        manifest = dict(protocol=1, track=guard.TRACE, inputs={}, engine_sha256=trace.down.PINS['helpfix'],
                        outputs={str(p): trace.down._identity(p) for p in (self.binary, source)},
                        linked_sha256=[self.hash, self.hash])
        self.path.write_text(json.dumps(manifest))
        self.path.chmod(0o400)
        self.cfg = trace.trial(self.stock, self.run)
        self.spec = dict(trace.recipe(self.stock, self.run), parent='a'*64)
        files = {str(p): {'sha': trace.down._digest(p)} for p in (self.binary, source, self.path)}
        files[self.stock['exe']] = {'sha': trace.down.PINS['helpfix']}
        self.plan = dict(run=str(self.run), track=guard.TRACE, cfg=self.stock, trial=self.cfg, spec=self.spec,
                         binary=trace.down.PINS['helpfix'], inputs=files, profile='SOLO')

    def test_device_hits_and_exact_arm_are_mandatory(self):
        env = self.spec['env'][trace.ARM]
        cfg = dict(self.cfg, extra_env=env)
        self.assertNotIn('STRATA_VERIFY_DEVICE_HITS', env)
        self.assertEqual(trace.arm_digest(self.plan, trace.ARM, cfg), self.hash)
        for name, candidate in (('A1', cfg), ('trace', dict(cfg, exe=self.stock['exe'])),
                                ('trace', dict(cfg, extra_env=dict(env, STRATA_VERIFY_DEVICE_HITS='0'))),
                                ('trace', dict(cfg, args=[*cfg['args'], '--adapt-interval', '2']))):
            with self.assertRaises(Invalid):
                trace.arm_digest(self.plan, name, candidate)
        with self.assertRaises(Invalid):
            trace.arm_digest(dict(self.plan, track=guard.CAPTURE), trace.ARM, cfg)

    def test_candidate_bytes_and_even_uninterpreted_manifest_edits_are_bound(self):
        trace.verify(self.plan)
        for path, data in ((self.path, b' '), (self.binary, b'changed')):
            old = path.read_bytes()
            mode = path.stat().st_mode & 0o777
            path.chmod(0o600)
            path.write_bytes(old+data)
            path.chmod(mode)
            with self.assertRaises(Invalid):
                trace.verify(self.plan)
            path.chmod(0o600)
            path.write_bytes(old)
            path.chmod(mode)

    def test_two_different_links_are_not_a_reproduction(self):
        manifest = json.loads(self.path.read_bytes())
        manifest['linked_sha256'][1] = 'f'*64
        self.path.chmod(0o600)
        self.path.write_text(json.dumps(manifest))
        self.path.chmod(0o400)
        with self.assertRaises(Invalid):
            trace.recipe(self.stock, self.run)


class TraceCuts(unittest.TestCase):
    def test_forced_early_landing_and_unapplied_tail_are_not_the_same(self):
        initial = 'INIT 1 40 256 9400 2 4 1060320051 1069547520 96 96\n'
        initial += ''.join(tag+' 0'*10240+'\n' for tag in ('SLOTS', 'RAM', 'PIN', 'USAGE'))
        initial += ''.join(f'PRE {i} 3\n' for i in range(7))
        raw = initial.encode()
        offsets = [len(raw)]
        for i in range(24):
            block = f'REQUEST {i}\nDRAIN\n'
            if i == 4:
                block += 'APPLY 1 0 1\n'
            if not i:
                block += 'PRE 7 3\n'
            block += f'PRE {8+i} 3\nDEC {i+1} 1\n'
            if i in (3, 23):
                block += f'ROUND {i+1} 99 1 1\nSWAP 10 11 12 1069547520 2\n'
            block += f'END {i} 310 320 0 {int(i in (3, 23))}\n'
            raw += block.encode()
            offsets.append(len(raw))
        rows = [dict(n=2, out=1, native={}) for _ in range(24)]
        counters = [(310, 320, 0)] * 24
        result = trace._events(BytesIO(raw), offsets, rows, counters)
        self.assertEqual((result['launches'], result['applied'], result['swaps']), (32, 1, 2))
        for a, b in ((b' 2 4 1060', b' 1 4 1060'), (b'PRE 8 ', b'PRE 9 '),
                     (b'END 7 ', b'END 6 '), (b'APPLY 1 0 1', b'APPLY 1 0 2'),
                     (b'310 320', b'311 320'), (b'DRAIN', b'ERROR'), (b'REQUEST 8', b'REQUEST 7')):
            with self.assertRaises(Invalid):
                trace._events(BytesIO(raw.replace(a, b, 1)), offsets, rows, counters)
        for data in (raw[:-1], raw+b'DRAIN\n'):
            with self.assertRaises(Invalid):
                trace._events(BytesIO(data), offsets, rows, counters)


if __name__ == '__main__':
    unittest.main()

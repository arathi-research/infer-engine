import hashlib
from pathlib import Path
import tempfile
import unittest

import deep256_campaign_capture as capture
import deep256_campaign_guard as guard
from deep256_panel import Invalid
import test_deep256_campaign_policy as recipes


class Capture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        self.dump = self.run / capture.DUMP
        self.dump.write_bytes(b'a' * 4096)
        self.dump.chmod(0o600)

    def test_only_one_host_planned_worker_without_challenger_or_extra_trace(self):
        fixture = recipes.Plan()
        fixture.setUp()
        spec = capture.prepare(fixture.stock, self.run, guard.CAPTURE)
        self.assertEqual(spec['order'], ['capture'])
        self.assertEqual(spec['env'], {'capture': dict(STRATA_VERIFY_DEVICE_HITS='0',
                         STRATA_ROUTE_DUMP=str(self.run/'comparison'/'capture'/capture.DUMP))})
        self.assertLess(spec['minimum_s'] + guard.RESERVE, guard.limit(guard.CAPTURE))
        for extra in ({'STRATA_PCIE_MIN1': '1'}, {'STRATA_SPEC_TRACE': 'private'}):
            with self.assertRaises(Invalid):
                capture.prepare(dict(fixture.stock, extra_env=extra), self.run, guard.CAPTURE)

    def test_ownership_and_size_before_and_after_a_request(self):
        first, _ = capture._position(self.dump)
        original = self.dump.rename(self.run/'original')
        with self.assertRaises(Invalid):
            capture._position(self.dump, first)
        self.dump.symlink_to(original)
        with self.assertRaises(RuntimeError):
            capture._position(self.dump, first)
        self.dump.unlink()
        self.dump.write_bytes(original.read_bytes())
        self.dump.chmod(0o600)
        with self.assertRaises(Invalid):
            capture._position(self.dump, first)
        with self.dump.open('ab') as stream:
            stream.truncate(capture.MAX_BYTES + 1)
        with self.assertRaises(Invalid):
            capture._position(self.dump)

    def test_seal_limits_buffered_suffix_and_binds_final_bytes(self):
        identity, initial = capture._position(self.dump)
        saved = dict(route_offsets=[initial], route_identity=identity)
        with self.dump.open('ab') as stream:
            stream.write(b'b' * 4097)
        with self.assertRaisesRegex(Invalid, 'tail'):
            capture._seal(self.dump, saved)
        with self.dump.open('ab') as stream:
            stream.truncate(initial + 4096)
        receipt = capture._seal(self.dump, saved)
        self.assertEqual(receipt['dump_sha256'], hashlib.sha256(b'a' * 4096 + b'b' * 4096).hexdigest())
        self.assertEqual(self.dump.stat().st_mode & 0o777, 0o400)
        with self.assertRaisesRegex(Invalid, 'sealed'):
            capture.reduce(self.run, dict(saved, route_offsets=[initial+1]), receipt, [], '')
        self.dump.chmod(0o600)
        self.dump.write_bytes(b'c' * 8192)
        self.dump.chmod(0o400)
        with self.assertRaisesRegex(Invalid, 'digest'):
            capture.reduce(self.run, saved, receipt, [], '')


if __name__ == '__main__':
    unittest.main()

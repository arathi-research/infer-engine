#!/usr/bin/env python3
"""Exercise real sandbox memory limits; requires bubblewrap and user cgroup limits."""
import json
from pathlib import Path
import tempfile
import unittest

from quality_sandbox import run_check


class SandboxMemoryContract(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='quality-sandbox-smoke-')
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.workspace = root / 'input'
        self.checks = root / 'checks'
        self.workspace.mkdir()
        self.checks.mkdir()
        (self.workspace / 'numbers.json').write_text('[2, 3, 5]\n', encoding='utf-8')

    def run_script(self, source):
        # run_check assigns a fresh UUID unit, waits, and collects/stops its cgroup.
        (self.checks / 'check.py').write_text(source, encoding='utf-8')
        task = {'id': 'sandbox-memory-smoke', '_checks_dir': str(self.checks),
                'checks': {'memory': {'argv': ['/usr/bin/python3', '-I', '/checks/check.py']}}}
        return run_check(task, self.workspace, 'memory')

    def test_ordinary_check_inherits_soft_and_hard_address_space_limit(self):
        result = self.run_script('''import json, pathlib, resource
values = json.loads(pathlib.Path('/work/numbers.json').read_text())
pathlib.Path('/work/build/total.txt').write_text(str(sum(values)))
print(json.dumps({'total': sum(values), 'address_space': resource.getrlimit(resource.RLIMIT_AS)}))
''')
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['exit_code'], 0, result)
        self.assertEqual(result['stderr'], '', result)
        self.assertFalse(result['output_truncated'], result)
        self.assertEqual(json.loads(result['stdout']),
                         {'total': 10, 'address_space': [768 * 1024**2, 768 * 1024**2]})
        self.assertEqual((self.workspace / 'numbers.json').read_text(), '[2, 3, 5]\n')
        self.assertFalse((self.workspace / 'build').exists())

    def test_oversized_virtual_allocation_is_rejected_without_timeout(self):
        result = self.run_script('''import errno, mmap, sys
# Reserve virtual space only: never touch pages, even if containment regresses.
try:
    mapping = mmap.mmap(-1, 769 * 1024**2)
except OSError as error:
    if error.errno != errno.ENOMEM:
        raise
    print('allocation rejected: ENOMEM', file=sys.stderr)
    raise SystemExit(23)
else:
    mapping.close()
    print('unexpected allocation success')
''')
        self.assertFalse(result['ok'], result)
        self.assertEqual(result['exit_code'], 23, result)
        self.assertEqual(result['stdout'], '', result)
        self.assertEqual(result['stderr'], 'allocation rejected: ENOMEM\n', result)
        self.assertFalse(result['output_truncated'], result)
        self.assertNotIn('error', result)


if __name__ == '__main__':
    unittest.main()

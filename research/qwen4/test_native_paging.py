"""Portable paging diagnostics and native file verification. No real swap or GPU."""
import errno
import hashlib
import json
import os
import struct
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import native_paging as paging
import run_native_smoke as smoke
import warm_coordinator as warm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
try:
    import picker_paging
    import deep256_nano_guard as guard
finally:
    sys.path.pop(0)


def edges():
    start = dict(boot='test', end_ns=100, host=[21, 8], after=[21, 8],
                 scope=dict(identity=[1, 2], pages=[12, 4], members={'8:92': ['omp', 128, 30]}))
    end = dict(boot='test', end_ns=200, host=[24, 9], after=[24, 9],
               scope=dict(identity=[1, 2], pages=[14, 4], members={'8:92': ['omp', 120, 32]}))
    return start, end


class Attribution(unittest.TestCase):
    def test_terminal_and_unrelated_reads_do_not_cancel_each_other(self):
        start, end = edges()
        report = paging.summarize([start, end])
        self.assertEqual(report['page_pairs'], dict(host=[3, 1], terminal=[2, 0], outside=[1, 1], unknown=[0, 0]))
        self.assertEqual(report['events'][0]['coincident_task'], 'omp')
        self.assertNotIn('8:92', str(report))

    def test_moving_scan_recycled_group_or_unbalanced_accounting_stays_unknown(self):
        for change in ('skew', 'identity', 'reset', 'excess', 'gone'):
            with self.subTest(change=change):
                start, end = edges()
                if change == 'skew':
                    start['after'][0] += 1
                elif change == 'identity':
                    end['scope']['identity'][1] += 1
                elif change == 'gone':
                    end['scope'] = None
                else:
                    end['scope']['pages'][0] = 11 if change == 'reset' else 16
                result = paging.summarize([start, end])
                self.assertEqual(result['page_pairs']['unknown'], [3, 1])
                self.assertIsNone(result['events'][0]['terminal'])
                self.assertIsNone(result['events'][0]['coincident_task'])

    def test_pid_reuse_churn_missing_or_ambiguous_faults_give_no_task(self):
        for members in (None, {'8:93': ['omp', 120, 32]}, {'8:92': ['omp', 128, 32]},
                        {'8:92': ['omp', 120, 30]}, {'8:92': ['other', 120, 32]},
                        {'8:92': ['omp', 120, 32], '9:87': ['other', 112, 90]}):
            with self.subTest(members=members):
                start, end = edges()
                end['scope']['members'] = members
                if members and len(members) == 2:
                    start['scope']['members']['9:87'] = ['other', 116, 88]
                event = paging.summarize([start, end])['events'][0]
                self.assertEqual(event['terminal'], [2, 0])
                self.assertIsNone(event['coincident_task'])

    def test_final_sample_rejects_host_read_even_with_known_outside_source(self):
        trace = paging.Trace()
        start, end = edges()
        rows = [dict(end_ns=100, pswpin=21, pswpout=8, oom_kill=0),
                dict(end_ns=200, pswpin=22, pswpout=8, oom_kill=0)]
        with (patch.object(guard, '_counters', side_effect=rows),
              patch.object(paging, '_scope', return_value=start['scope']),
              patch.object(paging.fences, '_pages', side_effect=[[21, 8], [22, 8]])):
            host = guard.Host(lambda row: picker_paging.Paging(4096, dict(row, boot='test')),
                              lambda: 'test', trace=trace)
            host.done.set()
            host.thread.start()
            receipt = host.finish()
        self.assertTrue(receipt['warning'])
        self.assertEqual(receipt['swap_in_pages'], 1)
        self.assertEqual(trace.report(receipt)['summary']['page_pairs']['outside'], [1, 0])
        for field in ('samples', 'swap_in_pages'):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                trace.report(dict(receipt, **{field: 0}))
        for key, value in (('boot', 'rebooted'), ('end_ns', 99), ('host', [20, 8])):
            with self.assertRaisesRegex(ValueError, 'reset'):
                paging.summarize([start, dict(end, **{key: value})])


class CoordinatorAdvice(unittest.TestCase):
    def test_selects_only_swapped_private_anonymous_data_not_code_or_files(self):
        maps = '''1000-5000 rw-p 00000000 00:00 0
Swap: 8 kB
6000-7000 rw-p 00000000 00:00 0 [heap]
Swap: 4 kB
8000-9000 rw-p 00000000 00:00 0 [anon:allocator]
Swap: 0 kB
9000-a000 rwxp 00000000 00:00 0
Swap: 4 kB
a000-b000 rw-p 00000000 08:02 45 /file
Swap: 4 kB
b000-c000 rw-s 00000000 00:00 0
Swap: 4 kB'''
        self.assertEqual(list(warm._ranges(maps.splitlines())), [(4096, 16384, 8), (24576, 4096, 4)])
        with self.assertRaisesRegex(ValueError, 'invalid mapping'):
            list(warm._ranges(['1000-2000 rw-p 00000000 00:00 0', 'Swap: 8 kB']))

    def test_stale_witness_cannot_select_a_reused_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'proof'
            path.write_text(json.dumps([dict(pid=os.getpid(), start=123)]))
            path.chmod(0o400)
            error = 'generation changed' if os.getuid() else 'not as root'
            with (patch.object(warm, '_target', return_value=dict(pid=os.getpid(), start=124)),
                  self.assertRaisesRegex(ValueError, error)):
                warm.warm(path, apply=True)

    def test_swapped_runs_exclude_guards_and_present_pages_across_block_boundary(self):
        swap, guard_marker, present = 1 << 62, (1 << 62) | (1 << 58), 1 << 63
        page = warm._PAGE
        with tempfile.TemporaryFile() as pm:
            pm.seek(8190*8)
            pm.write(struct.pack('=8Q', present, swap, swap, guard_marker, swap, 0, swap, swap))
            pm.flush()
            mappings = [(0, 8198*page, 20)]
            self.assertEqual(list(warm._swapped(pm.fileno(), mappings)),
                             [(8191*page, 2*page), (8194*page, page), (8196*page, 2*page)])
            pm.truncate(8197*8)
            with self.assertRaisesRegex(ValueError, 'incomplete page map'):
                list(warm._swapped(pm.fileno(), mappings))

    def test_duplicate_target_refused_before_any_hint(self):
        if not os.getuid():
            self.skipTest('coordinator tool refuses root')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'proof'
            bound = dict(pid=os.getpid(), start=123, group_inode=456)
            path.write_text(json.dumps([bound, bound]))
            path.chmod(0o400)
            with (patch.object(warm, '_target', return_value=bound),
                  patch.object(warm, '_ranges', return_value=[]),
                  patch.object(warm, '_advise') as advice,
                  self.assertRaisesRegex(ValueError, 'duplicate')):
                warm.warm(path, apply=True)
            advice.assert_not_called()


class FileVerification(unittest.TestCase):
    def test_partial_reads_preserve_digest_including_tail_and_detect_early_eof(self):
        data = bytes(range(251))*5003
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.bin'
            path.write_bytes(data)
            # CI kernels may predate RWF_DONTCACHE. Exercise actual short positional reads.
            preadv = os.preadv
            def partial(fd, buffers, offset, flags):
                return preadv(fd, [buffers[0][:65519]], offset)
            with patch.object(os, 'preadv', side_effect=partial):
                self.assertEqual(smoke._stream_sha(path, len(data)), hashlib.sha256(data).hexdigest())
                with self.assertRaisesRegex(RuntimeError, 'truncated'):
                    smoke._stream_sha(path, len(data)+1)

    def test_unsupported_advice_or_changed_file_aborts_large_input_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'asset'
            with path.open('wb') as f:
                f.truncate(65 << 20)
            with (patch.object(os, 'preadv', side_effect=OSError(errno.EOPNOTSUPP, 'unsupported')),
                  self.assertRaises(OSError) as exc):
                smoke._bindings(None, [path])
            self.assertEqual(exc.exception.errno, errno.EOPNOTSUPP)
            def changed(file, size):
                file.write_bytes(b'changed')
                return '0'*64
            with patch.object(smoke, '_stream_sha', side_effect=changed), self.assertRaisesRegex(RuntimeError, 'changed'):
                smoke._bindings(None, [path])


if __name__ == '__main__':
    unittest.main()

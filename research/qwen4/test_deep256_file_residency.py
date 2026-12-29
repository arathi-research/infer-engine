from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest

import deep256_file_residency as residency
from deep256_panel import Invalid


def _frozen(path, contents):
    st = path.stat()
    return dict(stamp=[str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns],
                sha=sha256(contents).hexdigest())


class FileResidencyTests(unittest.TestCase):
    def test_selects_frozen_backing_not_implicit_sibling_or_support_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            native = root / 'native.gguf'
            ple = root / 'model-00002-of-00002.gguf'
            pack, draft = root / 'pack', root / 'draft'
            pack.mkdir()
            draft.mkdir()
            files = [native, ple, pack / 'dense.bin', draft / 'dense.bin', draft / 'experts.bin',
                     root / 'model-00001-of-00002.gguf', pack / 'profile.bin', draft / 'draft_vocab.bin']
            plan = dict(cfg=dict(args=['--native', str(native), '--ple-gguf', str(ple), '--pack', str(pack),
                                       '--mtp', str(draft)], mtp=True), inputs={})
            for path in files:
                path.write_bytes(b'weight')
                plan['inputs'][str(path)] = _frozen(path, b'weight')
            bindings = residency._bindings(plan)
            self.assertEqual({path for _, path, _ in bindings}, set(files[:5]))
            del plan['inputs'][str(ple)]
            with self.assertRaisesRegex(Invalid, 'unbound weight source'):
                residency._bindings(plan)

    def test_actual_mincore_on_owned_readonly_inode_counts_both_roles_once(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            native, ple = root / 'native', root / 'ple'
            page = os.sysconf('SC_PAGE_SIZE')
            contents = b'x' * (page + 17)
            native.write_bytes(contents)
            os.link(native, ple)
            native.chmod(0o444)
            bindings = [(role, path, _frozen(path, contents)['stamp'])
                        for role, path in (('native', native), ('ple', ple))]
            result = residency._capture(bindings)
            artifact, = result['artifacts']
            self.assertEqual(artifact['roles'], ['native', 'ple'])
            self.assertEqual(artifact['access'], 'owner')
            self.assertEqual(artifact['tail_bytes'], 17)
            self.assertEqual(result['capture']['pages_per_sweep'], 2)
            first, second = artifact['sweeps']
            self.assertEqual(first['resident_pages'], artifact['stable_resident_pages'] + artifact['lost_pages'])
            self.assertEqual(second['resident_pages'], artifact['stable_resident_pages'] + artifact['gained_pages'])
            self.assertEqual([x['read_bytes_delta'] for x in result['capture']['sweeps']], [0, 0])

    def test_same_size_replacement_does_not_inherit_the_frozen_identity(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source, replacement = root / 'source', root / 'replacement'
            source.write_bytes(b'same')
            replacement.write_bytes(b'same')
            stamp = _frozen(source, b'same')['stamp']
            replacement.replace(source)
            with self.assertRaisesRegex(Invalid, 'frozen weight identity changed'):
                residency._capture([('native', source, stamp)])

    def test_special_file_is_not_opened_as_weight_data(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'source'
            os.mkfifo(path)
            st = path.stat()
            stamp = [str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
            with self.assertRaisesRegex(Invalid, 'nonempty regular file'):
                residency._capture([('native', path, stamp)])

    def test_transition_counts_and_warm_gate_use_low_bit_and_logical_tail_bytes(self):
        page, tail = 4096, 17
        first = bytes([0x81] * 19 + [0x80])
        second = bytes([0x03] * 18 + [0xfe, 0xff])
        report = residency._summarize(first, second, 19 * page + tail, page)
        self.assertEqual((report['stable_resident_pages'], report['gained_pages'], report['lost_pages']), (18, 1, 1))
        self.assertEqual([(x['resident_pages'], x['resident_bytes'], x['warm']) for x in report['sweeps']],
                         [(19, 19 * page, True), (19, 18 * page + tail, False)])
        self.assertFalse(report['warm'])
        threshold = residency._summarize(first, first, 20 * page, page)
        self.assertTrue(threshold['warm'])


if __name__ == '__main__':
    unittest.main()

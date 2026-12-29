from pathlib import Path
import tempfile
import unittest

import deep256_arena_integrity as integrity
import deep256_campaign_down as down
from deep256_panel import Invalid
from test_deep256_campaign_down import layout_fixture


class ArenaIntegrityTests(unittest.TestCase):
    def test_native_layout_checks_every_tensor_and_extent(self):
        lines, header, size = layout_fixture()
        proof = down.layout_evidence('\n'.join(lines), header, size)
        self.assertEqual(proof['bytes_per_expert'], 1703936)
        self.assertEqual(proof['proven_tensor_ranges'], 120)
        row = header['tensors']['blk.39.ffn_down_exps.weight']
        row[0] = 23
        with self.assertRaises(ValueError):
            down.layout_evidence('\n'.join(lines), header, size)
        row[0] = 12
        row[2] += 32
        with self.assertRaises(ValueError):
            down.layout_evidence('\n'.join(lines), header, size)

    def test_sampled_arena_role_order_and_expert_pitch(self):
        # Two layers, four experts and nonuniform roles, with distinct bytes in each slice.
        sizes, experts = (7, 5, 9), 4
        source = bytearray()
        rows = []
        for layer in range(2):
            starts = []
            for role, size in enumerate(sizes):
                starts.append(len(source))
                for expert in range(experts):
                    value = bytes([1 + 16 * layer + 4 * role + expert]) * size
                    source.extend(value)
            rows.append(starts)
        descriptors = [[(start, size) for start, size in zip(row, sizes)] for row in rows]
        selection = [(0, 2, 3), (0, 1, 3)]
        with tempfile.TemporaryDirectory() as root:
            src = Path(root) / 'source'
            src.write_bytes(source)
            with src.open('rb') as f:
                fd = f.fileno()
                self.assertEqual(integrity._compare(fd, rows, descriptors, experts, sizes,
                                                    selection, chunk=3), 6 * sum(sizes))
                blob = integrity._scatter(fd, rows[1], sizes, 1)
                blob[sizes[0] + 1] ^= 1
                with self.assertRaisesRegex(Invalid, 'payload differs'):
                    integrity._check_blob(fd, blob, descriptors[1], sizes, 1, 3)
                changed = [list(row) for row in descriptors]
                changed[0][1] = (changed[0][1][0] + 1, sizes[1])
                with self.assertRaises(Invalid):
                    integrity._compare(fd, rows, changed, experts, sizes, selection, chunk=3)
                changed = [list(row) for row in descriptors]
                changed[1][2] = (changed[1][2][0], sizes[2] - 1)
                with self.assertRaises(Invalid):
                    integrity._compare(fd, rows, changed, experts, sizes, selection, chunk=3)
                changed = [list(row) for row in descriptors]
                changed[0].pop()
                with self.assertRaises(Invalid):
                    integrity._compare(fd, rows, changed, experts, sizes, selection, chunk=3)

    def test_alias_and_duplicate_samples_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'data'
            alias = Path(root) / 'alias'
            path.write_bytes(b'abcdefgh')
            alias.symlink_to(path)
            with self.assertRaises(Invalid):
                integrity._stamp(alias)
            with path.open('rb') as f:
                with self.assertRaises(Invalid):
                    integrity._compare(f.fileno(), [[0, 1, 2]], [[(0, 1), (1, 1), (2, 1)]],
                                       2, (1, 1, 1), [(0, 0)])


if __name__ == '__main__':
    unittest.main()

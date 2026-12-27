import unittest

import deep256_packed_census as p
from deep256_panel import Invalid


def matrix_set():
    tensors, index = [], []
    offset = 0
    for layer in range(40):
        for role, (k, n) in (p.SHARED | (p.GDN if layer%4 != 3 else p.QSA)).items():
            name = f'blk.{layer}.{role}.weight'
            # Same arena descriptor, different actual GGUF format on the recurrent gate and QKV.
            q8 = role not in ('attn_gate', 'attn_qkv')
            size = k*n//32*34 if q8 else k*n//256*144
            index.append(f'{name} 0 0 0 0 0 0 {k} {n} 8 0 32 0 0 0 0 0 0 0')
            tensors.append([name, 'Q8_0' if q8 else 'Q4_K', [k, n], offset, size])
            offset += size
    log = ('strata: sm_86 (Ampere): Q8_INPLACE Q8_INPLACE_MIN_OUT Q8_SM60_BPS\n'
           'native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place (658.8 MiB, +0.0 MiB VRAM)\n')
    return '\n'.join(index), [32, tensors], offset+32, log


def stream():
    for i in range(24):
        yield f'REQUEST {i}\n'.encode()
        yield f'DEC {i+1} {12 if i == 17 else 6}\n'.encode()
        yield f'END {i} 0 0 0 0\n'.encode()


class Packed(unittest.TestCase):
    def test_arena_descriptor_is_not_the_loaded_type(self):
        report = p.inventory(*matrix_set())
        self.assertEqual((report['projections'], report['packed']), (250, 190))
        self.assertEqual(report['packed_bytes'], 620*34*1024*1024//32)
        self.assertEqual(set(p.fragments(report['shapes'])), {'tpr8', 'tpr32'})

    def test_missing_repeated_wrong_shape_and_overlapping_extents(self):
        for modify in (lambda r: r.pop(), lambda r: r.append(r[-1]), lambda r: r[0][2].reverse(),
                       lambda r: r[1].__setitem__(3, 0), lambda r: r[-1].__setitem__(4, 1024),
                       lambda r: r[0].__setitem__(3, -32)):
            index, header, size, log = matrix_set()
            modify(header[1])
            with self.assertRaises(Invalid):
                p.inventory(index, header, size, log)

    def test_ambiguous_loader_or_rounded_size_mismatch(self):
        index, header, size, log = matrix_set()
        for bad in (log+log, log.replace('658.8', '658.7'), log.replace('190', '250'),
                    log.replace('Q8_SM60_BPS', 'Q8_PACKED')):
            with self.assertRaises(Invalid):
                p.inventory(index, header, size, bad)

    def test_physical_coverage_excludes_warmup_and_tool_and_splits_twelve(self):
        requests = [dict(groups=40, rows=1920) for _ in range(24)]
        requests[17] = dict(groups=80, rows=3840)
        report = p.widths(stream(), requests)
        self.assertEqual(report['physical'], {6: 23})
        self.assertEqual(report['strata'], [{6: 16}, {6: 5, 12: 1}])
        self.assertEqual(report['logical'], {6: 21, 12: 1})
        with self.assertRaises(Invalid):
            p.widths(list(stream())[:-1], requests)
        requests[17]['groups'] = 40
        with self.assertRaises(Invalid):
            p.widths(stream(), requests)

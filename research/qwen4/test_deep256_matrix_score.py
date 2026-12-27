import json
import unittest

from deep256_panel import Invalid
import deep256_matrix_score as score
import deep256_sm86 as sm


def body(split):
    ops = ['LDG.E R4, [R6.64]', 'LDS R5, [R7]']
    for i in range(8):
        dest = 'R1' if not split or i%2 == 0 else 'R2'
        acc = 'RZ' if i == 0 or split and i == 1 else dest
        ops.append('IDP.4A.S8.S8 '+dest+', R4.reuse, R5, '+acc)
    ops.append('IADD3 R1, R1, R2, RZ' if split else 'IMAD R1, R1, R5, RZ')
    return [f' /*{i*16:04x}*/ {s} ;' for i, s in enumerate(ops)]


def warp(ops):
    code = [' /*0000*/ ISETP.NE.AND P2, PT, R15, 0xa, PT ;', ' /*0010*/ @!P2 BRA `(.L_other) ;']
    for i, op in enumerate(ops*20, 2):
        code.append(f' /*{16*i:04x}*/'+op.split('*/')[1])
    return code+['.L_other:', ' /*ffff*/ IDP.4A.S8.S8 R1, R4, R5, RZ ;']


def kernels():
    return {role: dict(symbol='_Z'+name, k2048=sm._full_warp(warp(body(role == 'alternate'))),
                       **sm._body(warp(body(role == 'alternate')))) for role, name in sm.FUSED.items()}


def fixture():
    flags = 'phase1 phase0 scattered_output untouched_float_scratch guards immutable_inputs different_poisons '
    flags += 'fused_to_down grid_override_fallback unequal_caps_fallback'
    flags = dict.fromkeys(flags.split(), True)
    flags.update(integer_cases=512, hidden_bytes_per_entry=576)
    shapes = score.expected_shapes()
    return dict(schema=1, sm=86, seed=173, geometry=[23, 12, 2048, 512], parity=True, checks=flags,
                symbols={k: v['symbol'] for k, v in kernels().items()},
                launch_geometry=dict(grid_x=[16, 32], block_x=256, shared_bytes=[9216, 2304]),
                warmups=32, launches=128, triplets=12, l2_bytes=6 << 20, cap_basis='inferred', shapes=shapes,
                timings={key: [[i, 1, .9, 1.01] for i in range(12)] for key in shapes})


def verdict(row):
    return score.fused((json.dumps(row)+'\n').encode(), kernels())


class Lowering(unittest.TestCase):
    def test_interleaved_chains_are_not_a_text_count(self):
        rows = kernels()
        sm.fused_sites(rows)
        self.assertEqual(rows['alternate']['k2048']['chains'], {'4': 40})
        with self.assertRaises(Invalid):
            sm._full_warp(warp(body(True))[:-2])
        with self.assertRaises(Invalid):
            sm._full_warp(warp(body(True))[1:])
        for ops in (body(False), body(True)[:-1], [x.replace('S8.S8', 'S8.U8') for x in body(True)]):
            with self.assertRaises(Invalid):
                sm.fused_sites(dict(rows, alternate=dict(rows['alternate'], k2048=sm._full_warp(warp(ops)))))

    def test_constant_multiplicand_does_not_change_accumulator_position(self):
        ops = [op.replace('R5, RZ', 'c[0x2][0x0], RZ') for op in body(False)]
        self.assertEqual(sm._body(ops)['chains'], {'8': 1})
        with self.assertRaises(Invalid):
            sm._body([op.replace('R5, RZ', 'R5, 0xff') for op in body(False)])

    def test_other_architectures_and_duplicate_sections(self):
        text = 'arch = sm_90\n Function fused:\n REG:99 STACK:0 SHARED:0 LOCAL:0\n'
        text += 'arch = sm_86\n Function fused:\n REG:36 STACK:0 SHARED:128 LOCAL:0\n'
        resources = sm._resources(text, {'arm': 'fused'})
        lines = ['.section .text.fused, "ax"', *body(True)]
        self.assertEqual(sm.lower(lines, resources)['arm']['REG'], 36)
        with self.assertRaises(Invalid):
            sm.lower(lines+lines, resources)
        with self.assertRaises(Invalid):
            sm._resources(text+text, {'arm': 'fused'})


class MatrixEvidence(unittest.TestCase):
    def test_whole_path_and_secondary_veto(self):
        row = fixture()
        self.assertTrue(verdict(row)['screen'])
        for triple in row['timings']['t5']:
            triple[2] = 1.04
        result = verdict(row)
        self.assertFalse(result['screen'])
        self.assertEqual(result['secondary_regressions'], ['t5'])

    def test_shape_dispatch_and_scratch_witnesses(self):
        for updates in (('symbols', 'alternate', '_Zstock'), ('checks', 'phase1', False),
                        ('checks', 'hidden_bytes_per_entry', 512), ('launch_geometry', 'shared_bytes', [4096, 2304]),
                        ('checks', 'grid_override_fallback', False), ('checks', 'untouched_float_scratch', False)):
            row = fixture()
            row[updates[0]][updates[1]] = updates[2]
            with self.assertRaises(Invalid):
                verdict(row)
        row = fixture()
        row['shapes']['mix']['cap_counts_8_to_48'][0] += 1
        with self.assertRaises(Invalid):
            verdict(row)

    def test_control_drift_and_missing_or_bad_intervals(self):
        rows = [[i, 1., .94, 1.2] for i in range(12)]
        self.assertFalse(score.bracket(rows)['faster'])
        for data in (rows[::-1], rows[:-1], rows[1:]+[rows[-1]], [[0, 1., float('nan'), 1.]]+rows[1:],
                     [[0, 1, 0, 1]]+rows[1:], [[0, 1, 1]]+rows[1:]):
            with self.assertRaises(Invalid):
                score.bracket(data)

    def test_parity_failure_carries_no_timing(self):
        rejection = dict(parity=False, reason='guard-overrun')
        self.assertFalse(verdict(rejection)['timed'])
        with self.assertRaises(Invalid):
            verdict(dict(rejection, timings=fixture()['timings']))
        with self.assertRaises(Invalid):
            score.frame(b'{}\n{}\n')

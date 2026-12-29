import unittest

import deep256_paired_q8 as q
from deep256_panel import Invalid


def _image(*, paired_registers=40, spill=0, local_store=False, change=None):
    body = ['LDGSTS.E [R2], [R4]']*12 + ['LDGDEPBAR']*3
    body += ['LDG.E R4, [R6]', 'STS [R2], R4', 'DEPBAR.LE SB0, 0x0', 'BAR.SYNC 0x0', 'LDS R4, [R2]']
    for col in range(6):
        acc = f'R{20+col}'
        body.extend(f'IDP.4A.S8.S8 {acc}, R4, R5, {acc if i else "RZ"}' for i in range(4))
        body.extend(('FMUL R10, R11, R12', 'FFMA R9, R10, R11, R9'))
        for delta in (16, 8, 4, 2, 1):
            body.extend((f'SHFL.BFLY PT, R7, R8, {delta:#x}, 0x1f', 'FADD R8, R8, R7'))
        body.append('@P0 STG.E [R4], R8')
    sass = ['.headerflags @"EF_CUDA_64BIT_ADDRESS EF_CUDA_SM86"']
    resources, ptxas = ['arch = sm_86'], []
    for role, name in q.SYMBOLS.items():
        paired = role == 'paired'
        regs = paired_registers if paired else 40
        sass.append(f'.section .text.{name},"ax",@progbits')
        ops = list(body)
        if paired and change:
            index = ops.index(change[0])
            ops[index] = change[1]
        if paired and local_store:
            ops.append('STL [R1], R4')
        sass.extend(f' /*{16*i:04x}*/ {op} ;' for i, op in enumerate(ops))
        resources.extend((f' Function {name}:', f'  REG:{regs} STACK:0 SHARED:0 LOCAL:0'))
        ptxas.extend((f"ptxas info : Compiling entry function '{name}' for 'sm_86'",
                      f'ptxas info : Function properties for {name}',
                      f'    0 bytes stack frame, {spill if paired else 0} bytes spill stores, 0 bytes spill loads'))
    return '\n'.join(resources), '\n'.join(sass), '\n'.join(ptxas)


class PairedQ8Test(unittest.TestCase):
    def test_projection_edges_and_seeded_arithmetic(self):
        self.assertEqual([q.projection_row(b, w) for b, w in ((0, 0), (1, 0), (63, 7), (64, 0), (127, 7))],
                         [(0, 0), (0, 8), (0, 511), (1, 0), (1, 511)])
        for block, warp in ((-1, 4), (0, -1), (64, 8), (128, 0)):
            with self.subTest(block=block, warp=warp), self.assertRaises(Invalid):
                q.projection_row(block, warp)
        out = q.oracle()
        self.assertEqual(out['unique_writes_per_projection'], [3072, 3072])
        self.assertEqual(out['arithmetic_rows_per_projection'], [11, 11])

    def test_xor_order_not_sequential_sum(self):
        w, x = [0]*2048, [0]*2048
        d, s = [1]*64, [1]*64
        for lane, weight, scale in ((0, 1, 4096), (8, -1, 4096), (16, 1, 1)):
            w[lane*16], x[lane*16] = weight, 1
            d[lane//2] = s[lane//2] = scale
        # First XOR pairs lanes 0 and 16, rounding 2**24 + 1 back down.
        for compute in (q._stock_value, q._paired_value):
            self.assertEqual(q.FLOAT.pack(compute(w, d, x, s)), b'\x00'*4)

    def test_fixed_address_contract(self):
        base = (0x100000, 0x200000, 0x210000, 0x310000, 0x320000, 0x324000, 0x327000)
        q.address_contract(base)
        for index, address in ((0, 0), (2, base[0]), (4, base[4]+2), (6, base[5]+4), (6, (1 << 64)-4)):
            with self.subTest(index=index, address=address), self.assertRaises(Invalid):
                q.address_contract((*base[:index], address, *base[index+1:]))

    def test_bytes_preserve_both_projections_without_sharing(self):
        control, paired = q._launches(64, 64), q._launches(128)
        self.assertEqual((control['launches'], paired['launches']), (2, 1))
        for arm in (control, paired):
            self.assertEqual(arm['total_blocks'], 128)
            self.assertEqual(arm['weight_addressed_bytes'], 2_228_224)
            self.assertEqual(arm['output_addressed_bytes'], 24_576)
            self.assertEqual(arm['activation_unique_addressed_bytes'], 13_056)
            self.assertEqual(arm['activation_staged_read_bytes'], 1_671_168)

    def test_lowering_rejects_lost_dot_chain_warp_or_async_stage(self):
        self.assertTrue(q._screen(q._static(*_image())))
        for old, new in (('IDP.4A.S8.S8 R20, R4, R5, RZ', 'IDP.4A.U8.S8 R20, R4, R5, RZ'),
                         ('IDP.4A.S8.S8 R20, R4, R5, R20', 'IDP.4A.S8.S8 R21, R4, R5, RZ'),
                         ('SHFL.BFLY PT, R7, R8, 0x10, 0x1f', 'SHFL.BFLY PT, R7, R8, 0x10, 0x0f'),
                         ('DEPBAR.LE SB0, 0x0', 'NOP')):
            with self.subTest(bad=new):
                self.assertFalse(q._screen(q._static(*_image(change=(old, new)))))

    def test_compiled_resource_failures(self):
        kernels = q._static(*_image(paired_registers=41))
        self.assertEqual([kernels[k]['block_ceiling'] for k in ('control', 'paired')], [6, 5])
        self.assertFalse(q._screen(kernels))
        self.assertFalse(q._screen(q._static(*_image(spill=4))))
        self.assertFalse(q._screen(q._static(*_image(local_store=True))))
        res, sass, ptxas = _image()
        for bad in ((res.replace('sm_86', 'sm_80'), sass, ptxas),
                    (res, sass.replace('EF_CUDA_SM86', 'EF_CUDA_SM80 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM86)'), ptxas),
                    (res, sass, ptxas.replace('for \'sm_86\'', 'for \'sm_89\'')),
                    (res.replace('STACK:0', ''), sass, ptxas),
                    (res, sass, ptxas.rsplit('\n', 1)[0])):
            with self.assertRaises(Invalid):
                q._static(*bad)


if __name__ == '__main__':
    unittest.main()

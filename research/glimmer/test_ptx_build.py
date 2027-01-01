import unittest

import ptx_build


def verdict(split_pairs, extra='', stack=0):
    sass = resources = 'arch = sm_86\n'
    for name, pairs, frame in [('q4k_intrinsic', 0, 0), ('q4k_split', split_pairs, stack)]:
        resources += f'Function {name}:\n REG:24 STACK:{frame} SHARED:0 LOCAL:0\n'
        sass += f'Function : {name}\n'
        for i in range(8):
            acc = 'RZ' if i % 2 == 0 or i < 2 * pairs else f'R{i - 1}'
            sass += f'/*{16*i:04x}*/ IDP.4A.S8.S8 R{i}, R8, R9, {acc};\n'
    return ptx_build.inspect(sass + extra, resources)[1]


class PtxBuildTest(unittest.TestCase):
    def test_require_distinct_split_not_just_changed_code(self):
        self.assertEqual(verdict(2), 'distinct_codegen_only')
        self.assertEqual(verdict(0), 'reject_identical_sass')
        self.assertEqual(verdict(0, '/*0080*/ NOP;\n'), 'reject_unproven_split')
        self.assertEqual(verdict(1), 'reject_unproven_split')

    def test_reject_frame_or_predicated_spill(self):
        self.assertEqual(verdict(2, stack=16), 'reject_local_memory')
        self.assertEqual(verdict(2, '/*0080*/ @P0 STL [R1], R3;\n'), 'reject_local_memory')

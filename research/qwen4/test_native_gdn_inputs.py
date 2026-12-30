"""Portable reconstruction and scope-drift checks for the GDN panel."""
import copy
import unittest

import native_gdn_inputs as inputs
import native_payback_inputs as payback
from test_native_payback_inputs import Fragments, _plan


class GdnInputs(unittest.TestCase):
    def test_both_arms_reconstruct_payback_save_reuse(self):
        ref = Fragments()
        previous = _plan(ref)
        plan = inputs.make_plan(previous, ref)
        self.assertEqual(inputs.CASES, payback.CASES)
        self.assertEqual(inputs.STARTS, (0, 4, 8))
        self.assertEqual(plan['requests']['A'], previous['requests']['B'])
        self.assertEqual(plan['requests']['B'], previous['requests']['B'])
        self.assertIsNot(plan['requests']['A'], plan['requests']['B'])
        self.assertEqual(plan['specs'], previous['specs'])
        inputs.check_plan(plan, ref)

    def test_predecessor_and_each_new_scope_are_reconstructed(self):
        ref = Fragments()
        previous = _plan(ref)
        changed = copy.deepcopy(previous)
        changed['requests']['B'][12]['revision'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'payback plan drift'):
            inputs.make_plan(changed, ref)
        plan = inputs.make_plan(previous, ref)
        for variant, row, field, value in (('A', 0, 'op', 'split'), ('B', 11, 'revision', 'wrong'),
                                           ('A', 8, 'cut', 760)):
            changed = copy.deepcopy(plan)
            changed['requests'][variant][row][field] = value
            with self.subTest(variant=variant, row=row), self.assertRaisesRegex(ValueError, 'GDN plan drift'):
                inputs.check_plan(changed, ref)
        changed = copy.deepcopy(plan)
        changed['specs']['B2']['requests'][-1]['prompt_ids'][0] = True
        with self.assertRaisesRegex(ValueError, 'GDN plan drift'):
            inputs.check_plan(changed, ref)

    def test_rejects_identical_but_wrong_shared_cut(self):
        ref = Fragments()
        plan = inputs.make_plan(_plan(ref), ref)
        for batch in plan['requests'].values():
            for request in batch[8:]:
                request['cut'] += 8
        with self.assertRaisesRegex(ValueError, 'GDN plan drift'):
            inputs.check_plan(plan, ref)


if __name__ == '__main__':
    unittest.main()

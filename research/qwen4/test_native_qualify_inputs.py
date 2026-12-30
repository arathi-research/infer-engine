"""Portable reconstruction and drift checks for the qualification panel."""
import json
import unittest

import native_gdn_inputs as gdn
import native_qualify_inputs as inputs
from test_native_payback_inputs import Fragments, _plan as _payback_plan
from test_native_repair_inputs import _plan as _repair_plan
from test_native_session_inputs import _scope


def _previous(reference):
    # #219 preserves the #217 GDN diagnostic byte-for-byte.
    return gdn.make_plan(_payback_plan(reference), reference)


class QualifyInputs(unittest.TestCase):
    def test_both_placements_replay_the_full_saved_prefix_panel(self):
        ref = Fragments()
        previous = _previous(ref)
        plan = inputs.make_plan(previous, ref)
        historical = _repair_plan(ref)
        rows = historical['requests']['B']
        self.assertEqual(plan['marker'], previous['marker'])
        self.assertEqual(plan['requests'], {'A': rows, 'B': rows})
        self.assertEqual(plan['specs'], historical['specs'])
        self.assertEqual(len(rows), inputs.NROWS)
        self.assertEqual(inputs.NROWS, len(inputs.CASES))
        ops = ['save', *(['reuse'] * 5)]
        self.assertEqual([row['op'] for row in rows], ops + ['reset'] + ops)
        self.assertIsNone(inputs.CASES[6])
        self.assertEqual(rows[6], previous['requests']['B'][3])
        self.assertEqual(rows[6]['cut'], 0)
        self.assertEqual(len({_scope(rows[i]) for i in (0, 6, 7)}), 3)
        for start in (0, 7):
            with self.subTest(start=start):
                project = rows[start:start + 6]
                self.assertEqual({_scope(row) for row in project}, {_scope(project[0])})
                self.assertEqual([(row['share'], row['branch']) for row in project],
                                 list(inputs.CASES[start:start + 6]))
                self.assertEqual(len({row['branch'] for row in project}), 6)
        inputs.check_plan(json.loads(json.dumps(plan)), ref)

    def test_rejects_predecessor_drift_even_outside_the_marker(self):
        ref = Fragments()
        saved = json.dumps(_previous(ref))
        changed = json.loads(saved)
        changed['requests']['B'][11]['revision'] = changed['requests']['B'][12]['revision']
        with self.assertRaisesRegex(ValueError, 'GDN plan drift'):
            inputs.make_plan(changed, ref)
        changed = json.loads(saved)
        changed['specs']['B2']['requests'][3]['prompt_ids'][0] = True
        with self.assertRaisesRegex(ValueError, 'GDN plan drift'):
            inputs.make_plan(changed, ref)

    def test_rejects_matching_but_wrong_requests_and_token_specs(self):
        ref = Fragments()
        saved = json.dumps(inputs.make_plan(_previous(ref), ref))
        for ordinal, changes in ((1, {'branch': inputs.CASES[0][1]}),
                                 (6, {'op': 'reuse'}),
                                 (7, {'share': 'library'}),
                                 (8, {'generation': True}),
                                 (12, {'prompt': 'different repair'})):
            with self.subTest(ordinal=ordinal, changes=changes):
                changed = json.loads(saved)
                for rows in changed['requests'].values():
                    rows[ordinal].update(changes)
                with self.assertRaisesRegex(ValueError, 'qualification input plan drift'):
                    inputs.check_plan(changed, ref)
        changed = json.loads(saved)
        for rows in changed['requests'].values():
            for row in rows[7:]:
                row['cut'] += 8
        with self.assertRaisesRegex(ValueError, 'qualification input plan drift'):
            inputs.check_plan(changed, ref)
        changed = json.loads(saved)
        for spec in changed['specs'].values():
            rows = spec['requests']
            rows[12]['prompt_ids'] = rows[11]['prompt_ids']
        with self.assertRaisesRegex(ValueError, 'qualification input plan drift'):
            inputs.check_plan(changed, ref)

    def test_rejects_renderer_drift_even_when_text_is_unchanged(self):
        ref = Fragments()
        plan = inputs.make_plan(_previous(ref), ref)
        ref.crossing = ('telemetry',)
        with self.assertRaisesRegex(ValueError, 'qualification input plan drift'):
            inputs.check_plan(plan, ref)


if __name__ == '__main__':
    unittest.main()

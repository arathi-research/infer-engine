"""Synthetic private receipts for the offline grader only."""
import json
import unittest

from deep256_panel import Invalid, digest
from deep256_replay import (CUT_ORDER, PROBE_ORDER, ROUTE_ORDER, cut_decision, decision,
                            early_stop, probe_decision, route_decision)
from deep256_replay_fixture import SPLIT


_FROZEN = {key: digest('private-' + key) for key in ('fixture', 'build', 'recipe')}
_DELTA = dict(component='k', layer=3, position=20016, byte=15)


def bracket(head='reduction'):
    rows = []
    for arm in ('C1', 'S1', 'R', 'S2', 'C2'):
        row = dict(_FROZEN, arm=arm, worker='private-' + arm, safe=True, suffix=digest('suffix'),
                   position=20050, proposals=[81001, 81002], input=digest('input'),
                   selected=[81001, 81003, 81004], emitted=[81000, 81001, 81003, 81005], finish='stop')
        row[head] = digest(head)
        if arm in ('S1', 'R', 'S2'):
            row['capture'] = digest('split')
        if arm == 'R':
            row.update(restored=row['capture'], differences=dict(capture=None, S1=None, S2=None))
        rows.append(row)
    return rows


def change_restore(row):
    row.update(restored=digest('changed'), differences={k: _DELTA.copy() for k in ('capture', 'S1', 'S2')})


class CutReplay(unittest.TestCase):
    def rows(self):
        cold, saved, *_ = bracket()
        return [dict(saved if arm.startswith('S') else cold, arm=arm, worker=arm,
                     emitted=[81000, 81001, 81003, 81005]) for arm in CUT_ORDER]

    def grade(self, rows):
        def decode(ids):
            return {(81005,): '<|im_end|>', (81000, 81001, 81003): ' key ',
                    (81000, 81001, 81003, 1): 'key extra'}.get(tuple(ids), 'unknown')
        return cut_decision(rows, **_FROZEN, decode=decode, expected='key')

    def test_isolate_cut_capture_and_both(self):
        for suffix, verdict in (('aaa', 'not_reproduced'), ('abb', 'cut'),
                                ('aab', 'capture'), ('abc', 'both')):
            rows = self.rows()
            for row, outcome in zip(rows, suffix + suffix[::-1], strict=True):
                row['suffix'] = digest(outcome)
            result = self.grade(rows)
            self.assertEqual(result['verdict'], verdict)
            self.assertEqual(result['passed'], verdict == 'not_reproduced')
            self.assertTrue(all(result['exact'].values()))

    def test_flank_drift_blocks_both_contrasts(self):
        for index, key in ((5, 'suffix'), (4, 'input'), (3, 'capture')):
            rows = self.rows()
            rows[index][key] = digest('drift')
            result = self.grade(rows)
            self.assertEqual(result['verdict'], 'drift')
            self.assertIsNone(result['cut'])
            self.assertIsNone(result['capture'])

    def test_cut_forbids_snapshot_and_mixed_protocol(self):
        rows = self.rows()
        rows[1]['capture'] = digest('unwanted')
        for bad in (rows, bracket(), self.rows()[::-1]):
            with self.assertRaises(Invalid):
                self.grade(bad)

    def test_length_and_extra_text_never_count_as_exact(self):
        rows = self.rows()
        for row in rows:
            if row['arm'].startswith('C'):
                row['emitted'] += [0] * 60
                row['finish'] = 'length'
            if row['arm'].startswith('T'):
                row['emitted'].insert(-1, 1)
        result = self.grade(rows)
        self.assertEqual(result['length'], ['C1', 'C2'])
        self.assertEqual([arm for arm, ok in result['exact'].items() if ok], ['S1', 'S2'])
        rows[2]['emitted'][-1] = 3
        with self.assertRaises(Invalid):
            self.grade(rows)


class RouteReplay(unittest.TestCase):
    def rows(self, native='windows', windows='win', batch='cold'):
        cold = bracket()[0]
        rows = []
        for arm in ROUTE_ORDER:
            row = dict(cold, arm=arm, worker=arm, suffix=digest('cold'))
            if not arm.startswith('C'):
                path = dict(D=native, W='windows', B='batch')[arm[0]]
                row['route'] = dict(native=native, path=path, widths=[4]*8 if path == 'windows' else [32])
                row['suffix'] = digest(windows if path == 'windows' else batch)
            rows.append(row)
        return rows

    def grade(self, rows):
        def decode(ids):
            return '<|im_end|>' if ids == [81005] else 'key'
        return route_decision(rows, **_FROZEN, decode=decode, expected='key')

    def test_isolate_route_boundary_and_interaction(self):
        for win, batch, verdict in (('win', 'cold', 'route'), ('same', 'same', 'boundary'),
                                    ('win', 'other', 'both'), ('cold', 'cold', 'not_reproduced')):
            for native in ('windows', 'batch'):
                result = self.grade(self.rows(native, win, batch))
                self.assertEqual(result['verdict'], verdict)
                self.assertEqual(result['cold_vs_default'] is None,
                                 (win if native == 'windows' else batch) == 'cold')

    def test_drift_and_default_disagreement_block_attribution(self):
        rows = self.rows()
        rows[6]['route']['widths'] = [8]*4
        self.assertEqual(self.grade(rows)['verdict'], 'drift')
        rows[1]['route']['widths'] = [8]*4
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'default_mismatch')
        self.assertIsNone(result['windows_vs_batch'])
        rows = self.rows()
        for row in (rows[1], rows[6]):
            row['input'] = digest('other')
        self.assertEqual(self.grade(rows)['verdict'], 'default_mismatch')

    def test_incomplete_or_wrong_tail_is_not_evidence(self):
        for change in (dict(path='batch'), dict(widths=[31, True]), dict(widths=[32]),
                       dict(widths=[4]*7), dict(widths=[4]*8+[0]), dict(native='unknown')):
            rows = self.rows()
            rows[2]['route'].update(change)
            with self.assertRaises(Invalid):
                self.grade(rows)
        rows = self.rows()
        del rows[1]['route']
        with self.assertRaises(Invalid):
            self.grade(rows)


class ProbeReplay(unittest.TestCase):
    def rows(self):
        cold = bracket('logits')[0]
        rows = []
        for arm in PROBE_ORDER:
            row = dict(cold, arm=arm, worker=arm, route=dict(native='windows', path='batch', widths=[32]))
            if arm.startswith('P'):
                row['residuals'] = [digest(i) for i in range(33)]
            rows.append(row)
        return rows

    def grade(self, rows):
        def decode(ids):
            return '<|im_end|>' if ids == [81005] else 'key'
        return probe_decision(rows, **_FROZEN, decode=decode, expected='key')

    def test_cut_first_and_last_tail_and_final_token(self):
        for index, stage in ((0, 'cut'), (1, 'tail'), (32, 'tail'), (None, 'suffix')):
            rows = self.rows()
            rows[2]['suffix'] = digest('other')
            if index is not None:
                rows[4]['residuals'][index] = digest('earlier')
            result = self.grade(rows)
            self.assertEqual(result['first']['stage'], stage)
            if index is not None:
                self.assertEqual(result['first']['position'], SPLIT - 1 + index)
            self.assertEqual(result['verdict'], 'suffix_reproduced')
            self.assertEqual(result['probe_suffix_variants'], 2)
            self.assertFalse(result['passed'])

    def test_later_variation_and_stable_suffix_do_not_reproduce(self):
        rows = self.rows()
        rows[2]['logits'] = digest('head drift')
        rows[3]['input'] = digest('earlier')
        self.assertEqual(self.grade(rows)['first'], dict(stage='input'))
        rows[4]['residuals'][4] = digest('early')
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'other_probe_drift')
        self.assertEqual(result['first'], dict(stage='tail', position=SPLIT + 3))

    def test_readback_and_uninstrumented_drift_are_distinct(self):
        rows = self.rows()
        self.assertTrue(self.grade(rows)['passed'])
        rows[0]['suffix'] = digest('control')
        self.assertEqual(self.grade(rows)['verdict'], 'control_only')
        rows[-1]['suffix'] = rows[0]['suffix']
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'probe_mismatch')
        self.assertEqual(result['between'], dict(stage='suffix'))
        self.assertIsNone(result['first'])

    def test_incomplete_or_unexpected_sampling(self):
        for index, change in ((1, dict(residuals=[])), (2, dict(residuals=['bad']*33)),
                              (0, dict(residuals=[digest(0)]*33)),
                              (5, dict(route=dict(native='batch', path='batch', widths=[32]))),
                              (3, dict(route=dict(native='windows', path='batch', widths=[16, 16])))):
            rows = self.rows()
            rows[index].update(change)
            with self.assertRaises(Invalid):
                self.grade(rows)


class Replay(unittest.TestCase):
    def grade(self, rows):
        result = decision(rows, **_FROZEN)
        public = json.dumps(result, allow_nan=False)
        self.assertNotRegex(public, r'private|8100\d|[0-9a-f]{64}')
        return result

    def reject(self, rows):
        with self.assertRaises(Invalid) as exc:
            self.grade(rows)
        self.assertNotRegex(str(exc.exception), r'private|8100\d|[0-9a-f]{64}')

    def test_exact_agreement_with_either_head_path(self):
        for head in ('logits', 'reduction'):
            rows = bracket(head)
            self.assertTrue(self.grade(rows)['passed'])
            rows[2][head] = digest('changed')
            result = self.grade(rows)
            self.assertFalse(result['passed'])
            self.assertEqual(result['restore'], dict(stage=head))

    def test_one_ordered_independent_bracket_bound_to_frozen_identities(self):
        rows = bracket()
        self.reject(rows[:-1])
        self.reject(rows * 2)
        self.reject(rows[::-1])
        rows[-1]['worker'] = rows[0]['worker']
        self.reject(rows)
        for field in _FROZEN:
            rows = bracket()
            rows[2][field] = digest('other')
            self.reject(rows)
            for row in rows:
                row[field] = digest('other')
            self.reject(rows)

    def test_missing_ambiguous_or_impossible_observations(self):
        for index, field in ((0, 'suffix'), (1, 'capture'), (2, 'restored'), (2, 'differences'),
                             (3, 'proposals'), (4, 'input'), (4, 'reduction'), (2, 'selected')):
            rows = bracket()
            del rows[index][field]
            self.reject(rows)
        rows = bracket()
        rows[0]['capture'] = digest('split')
        self.reject(rows)
        rows = bracket()
        rows[2]['logits'] = rows[2].pop('reduction')
        self.reject(rows)
        for change in (dict(logits=digest('extra')), dict(input='private'), dict(safe=1),
                       dict(position=20051), dict(proposals=[True, 81002]), dict(selected=[81001]),
                       dict(selected=[81002, 81003, 81004]), dict(emitted=[81000]),
                       dict(emitted=[81000, 81001, -1]), dict(emitted=[81000] * 65),
                       dict(finish='private'), dict(finish='length'), dict(worker=' ')):
            rows = bracket()
            rows[2].update(change)
            self.reject(rows)

    def test_native_vocabulary_including_uncommitted_slots(self):
        for field in ('proposals', 'selected', 'emitted'):
            for token in (0, 248319):
                rows = bracket()
                for row in rows:
                    row[field][-1] = token
                self.assertTrue(self.grade(rows)['passed'])
            for token in (-1, 248320, 2**31 - 1, True, 1.0):
                rows = bracket()
                rows[2][field][-1] = token
                self.reject(rows)

    def test_immediate_failure_only_reports_direct_difference(self):
        for position in (SPLIT - 2, SPLIT - 1):
            for byte in (0, 3):
                delta = dict(component='ple_prev', layer=-1, position=position, byte=byte)
                row = dict(_FROZEN, arm='R', worker='private-R', safe=True, difference=delta)
                result = early_stop(row, **_FROZEN)
                self.assertEqual(result, dict(passed=False, verdict='round_trip', round_trip=delta))
                self.assertNotRegex(json.dumps(result), r'private|[0-9a-f]{64}')
                self.reject(bracket()[:2] + [row])
                rows = bracket()
                rows[2] = row
                self.reject(rows)

    def test_immediate_failure_requires_attested_native_divergence(self):
        row = dict(_FROZEN, arm='R', worker='private-R', safe=True, difference=_DELTA)
        self.assertEqual(early_stop(row, **_FROZEN)['round_trip'], _DELTA)

        def reject(receipt, frozen=_FROZEN):
            with self.assertRaises(Invalid) as exc:
                early_stop(receipt, **frozen)
            self.assertNotRegex(str(exc.exception), r'private|8100\d|[0-9a-f]{64}')

        for field in row:
            partial = row.copy()
            del partial[field]
            reject(partial)
        for field in _FROZEN:
            reject(dict(row, **{field: digest('other')}))
            malformed = {field: 'private'}
            reject(dict(row, **malformed), dict(_FROZEN, **malformed))
        for change in (dict(arm='S1'), dict(worker=' '), dict(safe=1), dict(safe=False),
                       dict(suffix=digest('suffix')), dict(selected=[81001]), dict(S2=_DELTA),
                       dict(difference=None), dict(difference={}), dict(difference=dict(_DELTA, raw='private'))):
            reject(dict(row, **change))
        reject(bracket())
        reject(dict(bracket()[2], difference=_DELTA))
        delta = dict(component='ple_prev', layer=-1, position=SPLIT - 1, byte=0)
        for change in (dict(layer=0), dict(position=SPLIT - 3), dict(position=SPLIT),
                       dict(byte=-1), dict(byte=4), dict(byte=False), dict(component='private')):
            reject(dict(row, difference=dict(delta, **change)))

    def test_split_comparisons_are_explicit_consistent_and_sanitized(self):
        rows = bracket()
        rows[2]['differences'].pop('S1')
        self.reject(rows)
        rows = bracket()
        rows[2]['differences']['capture'] = _DELTA
        self.reject(rows)
        change_restore(rows[2])
        self.assertEqual(self.grade(rows)['verdict'], 'round_trip')
        for value in (None, dict(_DELTA, component='private'), dict(_DELTA, layer=4),
                      dict(_DELTA, position=20017), dict(_DELTA, byte=512),
                      dict(_DELTA, raw='private'), dict(_DELTA, byte=True)):
            rows[2]['differences'] = dict(capture=value, S1=value, S2=value)
            self.reject(rows)
        change_restore(rows[2])
        rows[2]['differences']['S2']['byte'] += 1
        self.reject(rows)

    def test_either_or_both_control_drifts_preserve_direct_failure(self):
        for cold, segmented in ((True, False), (False, True), (True, True)):
            rows = bracket()
            change_restore(rows[2])
            if cold:
                rows[4]['emitted'][-1] += 1
            if segmented:
                rows[3]['capture'] = digest('other')
                rows[2]['differences']['S2'] = dict(_DELTA, byte=9)
            result = self.grade(rows)
            self.assertFalse(result['passed'])
            self.assertEqual(result['verdict'], 'drift')
            self.assertEqual(result['round_trip'], _DELTA)
            self.assertEqual(result['drift']['cold'], dict(stage='emitted', slot=4) if cold else None)
            self.assertEqual(result['drift']['segmented'], dict(stage='capture') if segmented else None)
            self.assertIsNone(result['segmentation'])
            self.assertIsNone(result['restore'])

    def test_pre_save_difference_is_not_a_restore_effect(self):
        rows = bracket()
        rows[2].update(capture=digest('other'), restored=digest('other'), suffix=digest('different'),
                       differences=dict(capture=None, S1=_DELTA, S2=_DELTA))
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'capture_drift')
        self.assertEqual(result['split'], dict(S1=_DELTA, S2=_DELTA))
        self.assertIsNone(result['round_trip'])
        self.assertIsNone(result['restore'])

    def test_segmentation_and_restore_are_separate_contrasts(self):
        rows = bracket()
        for row in rows[1:4]:
            row['suffix'] = digest('segmented')
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'segmentation')
        self.assertEqual(result['segmentation'], dict(stage='suffix'))
        self.assertIsNone(result['restore'])
        rows[2]['input'] = digest('different')
        result = self.grade(rows)
        self.assertEqual(result['verdict'], 'restore')
        self.assertEqual(result['restore'], dict(stage='input'))

    def test_only_first_comparable_mismatch_is_attributed(self):
        rows = bracket()
        r = rows[2]
        r['emitted'][2] = r['selected'][1] = 81006
        self.assertEqual(self.grade(rows)['restore'], dict(stage='selected', slot=2))
        r['reduction'] = digest('changed')
        r['input'] = digest('changed')
        self.assertEqual(self.grade(rows)['restore'], dict(stage='input'))
        r['proposals'][1] += 1
        self.assertEqual(self.grade(rows)['restore'], dict(stage='proposals', slot=2))
        r['emitted'][0] += 1
        self.assertEqual(self.grade(rows)['restore'], dict(stage='emitted', slot=1))
        r['suffix'] = digest('changed')
        self.assertEqual(self.grade(rows)['restore'], dict(stage='suffix'))

    def test_a_missing_slot_is_not_a_different_token(self):
        rows = bracket()
        rows[2]['emitted'].pop()
        self.assertEqual(self.grade(rows)['restore'], dict(stage='emitted_count'))
        rows[2]['proposals'].pop()
        rows[2]['selected'].pop()
        self.assertEqual(self.grade(rows)['restore'], dict(stage='proposals_count'))

    def test_length_never_passes_and_does_not_hide_earlier_evidence(self):
        rows = bracket()
        for row in rows:
            row['emitted'].extend([81007] * 60)
            row['finish'] = 'length'
        result = self.grade(rows)
        self.assertFalse(result['passed'])
        self.assertEqual(result['verdict'], 'length')
        self.assertEqual(result['length'], ['C1', 'S1', 'R', 'S2', 'C2'])
        for row in rows:
            if row['arm'] != 'R':
                row['finish'] = 'stop'
        self.assertEqual(self.grade(rows)['restore'], dict(stage='finish'))
        rows[2]['emitted'][6] += 1
        result = self.grade(rows)
        self.assertEqual(result['restore'], dict(stage='emitted', slot=7))
        self.assertEqual(result['length'], ['R'])

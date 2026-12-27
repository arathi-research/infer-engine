import copy
import json
import unittest

from deep256_panel import Invalid
import deep256_dense_score as s


def kernels():
    return {key: dict(symbol=symbol, IMMA=int(key in ('mma', 'tc1', 'tc2')), dp4a=0 if key == 'mma' else 8,
                      LDS=1, STS=1, SHARED=4096, signed_dp4a=8)
            for group in s.dense.FRAGMENTS.values() for key, symbol in group.items()}


def fixture():
    cols = list(s.WIDTHS)
    shape = dict(sm=86, type=23, k=2048, n=1024, b6=1, chunk_limit=8, seed=173, weight_bytes=1114112,
                 activation_bytes_per_col=8192, q8_bytes_per_col=2304, output_bytes_per_col=4096,
                 parity_slots=2, slots=96, l2_bytes=6291456, rotating_weight_bytes=106954752, beyond_l2=True,
                 warmups=32, calls=128, triplets=12, timing_unit='ms_per_128_complete_calls', widths=cols)
    integer = dict(cases=9, cells=1152, mma_symbol='deep256_dense_mma_fragment',
                   dp4a_symbol='deep256_dense_dp4a_fragment', mma_mismatches=0, dp4a_mismatches=0,
                   guards=True, inputs_unchanged=True)
    dispatch, times, floating = {}, {}, dict(inputs_unchanged=True)
    base = dict(max_abs=0., relative_rms=0., nonfinite=0, out_of_bound=0)
    for i, t in enumerate(cols):
        key = f't{t}'
        dispatch[key] = {name: s._graph(kernels(), t, tc) for name, tc in
                         (('control', False), ('tc', True), ('default', t >= 9))}
        floating[key] = dict(cells=t*2048, classification='exact', useful_columns=t, tile_columns=(8 if t <= 8 else 16),
                             bit_differences=0, signed_zero_only=0, default_differences=0, guards=True,
                             reproducible=True, q8_exact=True, q8_fixture=True, control_error=base.copy(),
                             tc_error=base.copy(), tc_vs_control=base.copy())
        times[key] = [dict(index=j, slot_offset=(31*i+17*j) % 96, ms=[1, .9 if t >= 8 else 1.1, 1]) for j in range(12)]
    return dict(schema=1, reason=None, parity=True, shape=shape, integer=integer, floating=floating,
                timings=times, dispatch=dispatch)


def evaluate(obj):
    return s.reduce((json.dumps(obj)+'\n').encode(), kernels())


class Dense(unittest.TestCase):
    def test_numeric_crossover_is_never_an_expert_finalist(self):
        f = fixture()
        f['floating']['t1'].update(classification='signed_zero_only', bit_differences=1, signed_zero_only=1)
        cell = f['floating']['t8']
        cell.update(classification='bounded_fp_difference', bit_differences=10)
        cell['tc_vs_control'].update(max_abs=.00001, relative_rms=.000001)
        r = evaluate(f)
        self.assertEqual(r['faster_widths'], [8, 9, 12, 16])
        self.assertFalse(r['screen'])
        self.assertFalse(r['bitwise_equal'])
        cell['classification'] = 'exact'
        with self.assertRaises(Invalid):
            evaluate(f)

    def test_actual_eight_column_chunking_and_nine_column_selector(self):
        f = fixture()
        paths = f['dispatch']['t9']
        self.assertEqual([x['grid'][0] for x in paths['control']['nodes']], [64, 8, 512, 256])
        self.assertEqual([x['grid'][0] for x in paths['default']['nodes']], [64, 8, 64])
        for width, arm in (('t8', 'tc'), ('t9', 'control')):
            bad = copy.deepcopy(f)
            bad['dispatch'][width]['default'] = bad['dispatch'][width][arm]
            with self.assertRaises(Invalid):
                evaluate(bad)
        paths['tc']['nodes'][1]['grid'][0] = 64
        with self.assertRaises(Invalid):
            evaluate(f)

    def test_guard_oracle_and_rotation_veto(self):
        for change in (lambda f: f['integer'].update(mma_mismatches=1),
                       lambda f: f['shape'].update(slots=1),
                       lambda f: f['floating']['t4'].update(default_differences=2),
                       lambda f: f['floating']['t4'].update(guards=False),
                       lambda f: f['floating']['t12'].update(tile_columns=12),
                       lambda f: f['floating']['t8']['tc_error'].update(out_of_bound=1),
                       lambda f: f['timings']['t1'][0].update(slot_offset=32)):
            f = fixture()
            change(f)
            with self.assertRaises(Invalid):
                evaluate(f)

    def test_arithmetic_diagnostics_cannot_turn_partial_timings_into_a_speed_claim(self):
        f = fixture()
        f['timings']['t6'].pop()
        raw = (json.dumps(f)+'\n').encode()
        diagnostic, _ = s.diagnostics(raw, kernels())
        self.assertTrue(diagnostic['parity'])
        self.assertFalse(diagnostic['screen'])
        self.assertTrue({'times', 'timings', 'faster_widths'}.isdisjoint(diagnostic))
        with self.assertRaises(Invalid):
            s.reduce(raw, kernels())

    def test_rejection_with_timing_is_invalid(self):
        f = fixture()
        f.update(parity=False, reason='floating-bound')
        with self.assertRaises(Invalid):
            evaluate(f)
        f['timings'] = None
        self.assertFalse(evaluate(f)['timed'])

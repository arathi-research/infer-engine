from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from deep256_panel import Invalid
import deep256_scale_study as study
from test_deep256_split_study import instructions, kernels


def site_fixture():
    controls = kernels()
    controls['producer'].update(REG=46, LDG=120, sites=768)
    stock = study.split.machine(instructions(), controls)
    stock['sites']['producer'].update({'LDG.E': 24, 'LDG.E.U8': 64, 'LDG.E.U16.CONSTANT': 32})
    candidate = deepcopy(controls)
    candidate['producer'].update(symbol='deep256_q8_aligned', REG=48, LDG=88, sites=700)
    code = [line.replace('deep256_q8_partial', 'deep256_q8_aligned') for line in instructions()]
    actual = study.split.machine(code, candidate, symbols=study.SYMBOLS)
    actual['sites']['producer'].update({'LDG.E': 24, 'LDG.E.U16': 32, 'LDG.E.U16.CONSTANT': 32})
    return controls, candidate, stock, actual


def fixture(host):
    # Synthetic validation input only; a fabricated payload is never evidence of a device run.
    symbols = dict(stock='example_t6', producer='deep256_q8_partial', aligned='deep256_q8_aligned',
                   join='deep256_q8_join')
    result = dict(eligible=True, host=host, linked={k: dict(symbol=v) for k, v in symbols.items()})
    data = dict(host, reason=None, device=dict(major=8, minor=6, sm_count=82), shapes=[])
    for frame, stock_ctas, tiles, joins in zip(host['shapes'], (64, 492), (32, 512), (24, 384), strict=True):
        y = {k: v for k, v in frame.items() if k.endswith('_digest') or k in ('n', 'output_cells', 'partial_cells')}
        y.update(repeats=2, dispatch={}, arms={})
        for name in ('stock', 'split', 'aligned'):
            y['arms'][name] = dict(output_mismatches=0, partial_mismatches=0, stock_mismatches=0,
                                   split_partial_mismatches=0, guard_failures=0, input_failures=0)
            if name == 'stock':
                chain = [dict(symbol='example_t6', block=[256, 1, 1], grid=[stock_ctas, 1, 1], dynamic_shared_bytes=13824)]
            else:
                chain = [dict(symbol='deep256_q8_'+('partial' if name == 'split' else 'aligned'),
                              grid=[tiles, 4, 1], block=[128, 1, 1], dynamic_shared_bytes=0),
                         dict(symbol='deep256_q8_join', grid=[joins, 1, 1], block=[128, 1, 1], dynamic_shared_bytes=0)]
            y['dispatch'][name] = dict(node_count=len(chain), nodes=chain, linear=True, matches=True)
        data['shapes'].append(y)
    return result, data


class Scale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/'proof'
            subprocess.run(['g++', *study.k16.HOST_FLAGS, study.HOST, '-o', exe], check=True, timeout=30)
            cls.host = study.host_proof(subprocess.check_output([exe], timeout=10))

    def test_alignment_and_poison_witnesses_are_mandatory(self):
        for key in ('alignment_checks', 'checked_partial_cells', 'guard_corruptions_rejected',
                    'partial_corruptions_rejected', 'output_corruptions_rejected'):
            wrong = deepcopy(self.host)
            wrong['shapes'][1][key] -= 1
            with self.assertRaises(Invalid):
                study.host_proof(json.dumps(wrong))
        wrong = deepcopy(self.host)
        wrong['shapes'][1]['input_digest'] = wrong['shapes'][0]['input_digest']
        with self.assertRaises(Invalid):
            study.host_proof(json.dumps(wrong))

    def test_register_cliff_or_remaining_byte_assembly_defeats_fewer_sites(self):
        control, candidate, original, changed = site_fixture()
        screen = study.compare(control, candidate, original, changed)
        self.assertTrue(screen['eligible'])
        self.assertEqual(screen['load_sites_saved'], 32)
        candidate['producer']['REG'] = 49
        changed['sites']['producer']['LDG.E.U8'] = 1
        candidate['producer']['sites'] = control['producer']['sites']
        screen = study.compare(control, candidate, original, changed)
        self.assertFalse(screen['eligible'])
        self.assertEqual(screen['warp_bounds'], [40, 36])
        self.assertCountEqual(screen['failures'], ('scale:resource_cliff', 'scale:unexpected_loads', 'scale:no_reduction'))
        changed['sites']['producer'].pop('LDG.E.U8')
        changed['sites']['producer']['LDG.E.U16.CONSTANT'] -= 1
        candidate['producer']['LDG'] -= 1
        self.assertIn('scale:unexpected_loads', study.compare(control, candidate, original, changed)['failures'])
        candidate['join']['LDG'] += 1
        with self.assertRaises(Invalid):
            study.compare(control, candidate, original, changed)

    def test_graph_identity_arithmetic_rejection_and_corruption(self):
        def payload(row):
            return (json.dumps(row)+'\n').encode()
        result, data = fixture(self.host)
        checked = study.device_proof(payload(data), result)
        self.assertEqual(checked['shapes'][1]['partial_cells'], 196608)
        for change in (lambda r: r['dispatch']['aligned']['nodes'].reverse(),
                       lambda r: r['dispatch']['stock']['nodes'][0].update(dynamic_shared_bytes=0),
                       lambda r: r['dispatch']['split'].update(linear=False),
                       lambda r: r['dispatch']['aligned']['nodes'][0].update(symbol='deep256_q8_partial'),
                       lambda r: r['dispatch']['split']['nodes'][0].update(grid=[32, 2, 1]),
                       lambda r: r['arms']['aligned'].update(guard_failures=1),
                       lambda r: r['arms']['stock'].update(input_failures=True),
                       lambda r: r['arms']['split'].update(partial_mismatches=1),
                       lambda r: r.update(repeats=1), lambda r: r.update(output_digest='0'*16)):
            altered = deepcopy(data)
            change(altered['shapes'][0])
            with self.assertRaises(Invalid):
                study.device_proof(payload(altered), result)
        for wrong in (dict(data, shapes=data['shapes'][:1]), dict(data, parity=False, reason='bit-parity')):
            with self.assertRaises(Invalid):
                study.device_proof(payload(wrong), result)
        with self.assertRaises(Invalid):
            study.device_proof(payload(data)*2, result)
        with self.assertRaises(Invalid):
            study.device_proof(payload(data), dict(result, eligible=False))

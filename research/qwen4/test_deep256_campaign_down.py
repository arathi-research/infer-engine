import json
from pathlib import Path
import struct
import unittest

import deep256_campaign_down as d


OLD = '_ZN6strata7kernels12_GLOBAL__N_118native_down_kernelILi12EEEvPKy'
MULTI = '_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi12ELb1ELb0EEEvPKy'
OTHER = MULTI.replace('Lb1ELb0E', 'Lb0ELb0E')
SYMBOLS = dict(old=OLD, multi=MULTI)


def timing_rows(mix=(1.28, 1.12, 1.28), **secondary):
    yield dict(protocol=1, phase=2, seed=173, sm=86, geometry=[23, 12, 2048, 512], **SYMBOLS,
               counts=list(range(9)), empty=True, bitwise=True, scratch=True, sentinels=True,
               warmups=32, launches=128)
    for width in range(9):
        samples = secondary.get(f't{width}', (1.28, 1.28, 1.28)) if width else mix
        for j in range(12):
            yield dict(width=width, triplet=j, ms=list(samples(j) if callable(samples) else samples))


def ndjson(rows):
    return ''.join(json.dumps(row) + '\n' for row in rows).encode()


def phase0(split, frame, **changes):
    header = dict(protocol=1, phase=0, seed=173, sm=86, geometry=[23, 12, 2048, 512], split=split,
                  down=MULTI if split else OLD, launches=[3, 3], supporting=[['_Zgate', '_Zswiglu']] * 2)
    return ndjson([dict(header, **changes)]) + frame


def full_frame():
    # Deliberately use unequal rows and real holes, so swapping or erasing an active row is observable.
    out = bytearray(b'\xff' * (2 * 512 + (49 + 4) * 8192))
    for i in range(36):
        offset = 256 + (1 + i + i // 4) * 8192
        out[offset:offset + 8192] = struct.pack('<f', 1 + i / 8) * 2048
    return bytes(out)


def layout_fixture():
    tensors = {}
    start = end = 4096
    lines = [f'# strata native experts v3: dimensions (n_expert 256, total {1703936 * 256 * 40}; offsets)']
    for i in range(40):
        positions = []
        for role, ty, shape, length in (('gate', 23, [2048, 512, 256], 142606336),
                                        ('up', 23, [2048, 512, 256], 142606336),
                                        ('down', 12, [512, 2048, 256], 150994944)):
            positions.append(end)
            tensors[f'blk.{i}.ffn_{role}_exps.weight'] = [ty, shape, end, length]
            end += length
        lines.append(' '.join(map(str, (i, 23, 12, i * 436207616, 1703936, *positions))))
    return lines, dict(data_start=start, model_counts=[40, 256, 8], tensors=tensors), end


class DecisionTests(unittest.TestCase):
    def test_exact_five_percent_time_threshold_and_full_phase_parity(self):
        frame = full_frame()
        report = d.decide(ndjson(timing_rows(mix=(1.0, .95, 1.0))), phase0(0, frame), phase0(1, frame), symbols=SYMBOLS)
        self.assertTrue(report['advance_to_serving_screen'])
        self.assertAlmostEqual(report['phase2']['results']['mix']['paired_ci95'][0], 1 / .95)
        thin = d.phase2_evidence(ndjson(timing_rows(mix=(1.0, .951, 1.0))), symbols=SYMBOLS)
        self.assertIn('mix-gain-below-5pct-time', thin['reasons'])

    def test_flat_drifts_and_overlapping_paired_interval(self):
        for mix, reason in (
            ((1, 1, 1), 'mix-gain-below-5pct-time'),
            ((1, .9, 1.2), 'mix-gain-not-above-flank-drift'),
            (lambda j: (1, .88 if j < 7 else 1.04, 1), 'mix-paired-lower-bound-not-above-one'),
        ):
            with self.subTest(reason=reason):
                result = d.phase2_evidence(ndjson(timing_rows(mix=mix)), symbols=SYMBOLS)
                self.assertFalse(result['passed'])
                self.assertIn(reason, result['reasons'])

    def test_every_secondary_class_checks_the_faster_control(self):
        for width in range(1, 9):
            result = d.phase2_evidence(ndjson(timing_rows(**{f't{width}': (1.1, 1.031, 1.0)})), symbols=SYMBOLS)
            self.assertEqual(result['reasons'], [f't{width}-regression'])
        result = d.phase2_evidence(ndjson(timing_rows(t5=(1, 1.03, 1.1))), symbols=SYMBOLS)
        self.assertTrue(result['passed'])

    def test_bad_triplets_and_missing_parity_fail_closed(self):
        for changes in (dict(triplet=1), dict(width=True), dict(ms=[1.28, True, 1.28]),
                        dict(ms=[1, 0, 1]), dict(ms=[1, 1e-200, 1]), dict(ms=[1, float('nan'), 1]),
                        dict(ms=[1, 1]), dict(arm='B')):
            with self.subTest(changes=changes):
                rows = list(timing_rows())
                rows[1].update(changes)
                with self.assertRaises(ValueError):
                    d.phase2_evidence(ndjson(rows), symbols=SYMBOLS)
        rows = list(timing_rows())
        with self.assertRaisesRegex(ValueError, 'incomplete phase-2'):
            d.phase2_evidence(ndjson(rows[:-12]), symbols=SYMBOLS)
        rows[0]['multi'] = OTHER
        rows[0]['scratch'] = False
        with self.assertRaisesRegex(ValueError, 'parity or dispatch missing'):
            d.phase2_evidence(ndjson(rows), symbols=SYMBOLS)

    def test_phase0_improper_dispatch_or_shifted_bytes(self):
        frame = full_frame()
        old = phase0(0, frame)
        for broken in (phase0(1, frame, down=OLD), phase0(1, frame, launches=[1, 1]), phase0(0, frame),
                       phase0(1, frame[:-1]), phase0(1, frame + b'x'), phase0(1, frame, geometry=[23, 12, 2048, 640])):
            with self.assertRaises(ValueError):
                d.phase0_evidence(old, broken, symbols=SYMBOLS)
        changed = bytearray(frame)
        changed[256 + 8192] ^= 1
        with self.assertRaisesRegex(ValueError, 'output drift'):
            d.phase0_evidence(old, phase0(1, changed), symbols=SYMBOLS)
        supporting = [['_ZaltGate', '_Zswiglu']] + [['_Zgate', '_Zswiglu']]
        with self.assertRaisesRegex(ValueError, 'supporting dispatch drift'):
            d.phase0_evidence(old, phase0(1, frame, supporting=supporting), symbols=SYMBOLS)

    def test_identical_corrupt_frames_are_not_parity(self):
        for offset, bits, reason in (
            (0, b'\x00', 'output guard'),
            (256, b'\x00', 'inactive destination'),
            (256 + 8192, b'\x00\x00\x80\x7f', 'non-finite output'),
            (256 + 49 * 8192 + 512, b'\x00', 'inactive destination'),
        ):
            with self.subTest(reason=reason, offset=offset):
                changed = bytearray(full_frame())
                changed[offset:offset + len(bits)] = bits
                with self.assertRaisesRegex(ValueError, reason):
                    d.phase0_evidence(phase0(0, changed), phase0(1, changed), symbols=SYMBOLS)


class StaticTests(unittest.TestCase):
    def test_all_layers_and_split_offsets_must_agree(self):
        rows, gg, size = layout_fixture()
        result = d.layout_evidence('\n'.join(rows), gg, size)
        self.assertEqual(result['proven_tensor_ranges'], 120)
        for name, idx, change, reason in (
            ('blk.39.ffn_down_exps.weight', 1, [2048, 512, 256], 'GGUF type, shape'),
            ('blk.32.ffn_gate_exps.weight', 0, 20, 'GGUF type, shape'),
            ('blk.0.ffn_up_exps.weight', 2, 4096, 'GGUF type, shape'),
        ):
            with self.subTest(name=name):
                old = gg['tensors'][name][idx]
                gg['tensors'][name][idx] = change
                with self.assertRaisesRegex(ValueError, reason):
                    d.layout_evidence('\n'.join(rows), gg, size)
                gg['tensors'][name][idx] = old
        # A pack and header made to agree on overlapping tensor ranges still fail.
        rows[1] = ' '.join(rows[1].split()[:6] + [str(4096), rows[1].split()[-1]])
        gg['tensors']['blk.0.ffn_up_exps.weight'][2] = 4096
        with self.assertRaisesRegex(ValueError, 'overlapping tensor ranges'):
            d.layout_evidence('\n'.join(rows), gg, size)

    def test_resources_require_both_right_sm86_instantiations(self):
        def resource(name, regs):
            return f' Function {name}:\n  REG:{regs} STACK:64 SHARED:2880 LOCAL:0 CONSTANT[0]:448\n'

        text = 'arch = sm_80\n' + resource(OLD, 128) + 'arch = sm_86\n' + resource(OLD, 32) + resource(MULTI, 64)
        result = d.resource_evidence(text.splitlines())
        self.assertEqual(result['old']['REG'], 32)
        self.assertEqual(result['multi']['STACK'], 64)
        with self.assertRaisesRegex(ValueError, 'unbound down symbols'):
            d.resource_evidence(text.replace(MULTI, OTHER).splitlines())
        with self.assertRaisesRegex(ValueError, 'duplicate SM86 resource'):
            d.resource_evidence((text + resource(MULTI, 64)).splitlines())

    def test_sass_static_sites_are_scoped_and_predicated_sites_count(self):
        def asm(name):
            return f'''//---------------- .text.{name} --------------------------
.section .text.{name},"ax",@progbits
 .sectioninfo  @"SHI_REGISTERS=56"
{name}:
 /*0000*/ MOV R1, c[0x0][0x28] ;
 /*0010*/ @!P0 LDG.E.128 R8, [R4.64] ;
 /*0020*/ IDP.4A.S8.S8 R4, R5, R6, R7 ;
 /*0030*/ @P0 BRA .L_x_1 ;
 /*0040*/ LDL R2, [R1] ;
'''
        text = asm(OLD) + asm(MULTI) + asm(OTHER)
        got = d.sass_evidence(text.splitlines(), SYMBOLS)
        self.assertEqual(got['multi']['global_loads'], [[16, 'LDG.E.128']])
        self.assertEqual(got['old']['local_loads'], [[64, 'LDL']])
        self.assertEqual(got['old']['dp4a'], [[32, 'IDP.4A.S8.S8']])
        with self.assertRaisesRegex(ValueError, 'missing SM86 SASS'):
            d.sass_evidence((asm(OLD) + asm(OTHER)).splitlines(), SYMBOLS)
        with self.assertRaisesRegex(ValueError, 'missing SM86 SASS'):
            d.sass_evidence(text.replace('IDP.4A.S8.S8', 'IMAD').splitlines(), SYMBOLS)

    def test_width_settings_do_not_leak_into_full_phase_control(self):
        base = Path('/private/scratch')
        specs = d._probe_specs(base, base / 'probe', base / 'lib', SYMBOLS)
        a, b = specs['phase0_control'], specs['phase0_split']
        self.assertEqual(a['probe_argv'], b['probe_argv'])
        self.assertEqual(b['env'], dict(a['env'], STRATA_KQ_SPLIT='1'))
        self.assertIn('CUDA_DISABLE_PTX_JIT=1', a['argv'])
        self.assertEqual(specs['phase2']['env']['STRATA_KQ_SPLIT'], '1')

    def test_compiler_record_rejects_non_stock_output_recipe(self):
        base = Path('/private/build')
        cu = base / 'kernel.cu'
        row = dict(file=str(cu), directory=str(base), command=f'/tools/nvcc -x cu -c {cu} -o kernel.o', output='kernel.o')
        self.assertEqual(d._compile_record([row], base, cu)[1], 'kernel.o')
        with self.assertRaisesRegex(ValueError, 'unexpected compile command'):
            d._compile_record([dict(row, command=row['command'] + ' --extra')], base, cu)


if __name__ == '__main__':
    unittest.main()

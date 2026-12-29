import hashlib
import io
import struct
import unittest

from deep256_panel import Invalid, digest
from deep256_prefill_series import ORDER, Series, reduce_prompt
from deep256_verifier_rows import LAYERS, schedule


H = '0' * 64
J = '1' * 64
PROMPT = [H] * 192


def receipt():
    plan = schedule([1] * 193, [2] * 11 + [248046])
    windows = []
    for w in plan:
        rows = [dict(input_sha256=digest(x), pick_sha256=H, logits_sha256=H,
                     layer_sha256=[H] * LAYERS) for x in w['inputs']]
        windows.append(dict(i=w['i'], p=w['p'], t=w['t'], k=w['k'],
                            input_sha256=digest(w['inputs']), rows=rows,
                            matched=0, would_accept=0))
    return dict(version=1, windows=windows, matched=0, would_accept=0)


def proof(label, cpu=None, slots=42):
    mode = 'auto' if label.startswith('D') else 'off'
    if cpu is None:
        cpu = int(mode == 'auto')
    return dict(expert_slots=slots, prefill=dict(mode=mode, cpu=cpu, tokens=192,
                chunks=1, resident=0, streamed=0, dma=0, readings=0))


def add(s, label, p=None, r=None, **kw):
    return s.add(label, PROMPT if p is None else p, receipt() if r is None else r,
                 proof(label, **kw))


class PrefillTests(unittest.TestCase):
    def test_wire_and_bad_data(self):
        row = struct.pack('<8192f', *([0.0] * 8192))
        header = struct.pack('<4sIII', b'PRF1', 192, 2048, 4)
        wire = header + row * 192
        self.assertEqual(reduce_prompt(io.BytesIO(wire)), [hashlib.sha256(row).hexdigest()] * 192)
        for bad in (b'', header[:-1], b'BAD!' + wire[4:],
                    struct.pack('<4sIII', b'PRF1', 191, 2048, 4) + wire[16:],
                    wire[:-1], wire + b'x',
                    header + struct.pack('<f', float('nan')) + wire[20:],
                    header + struct.pack('<f', float('inf')) + wire[20:]):
            with self.subTest(length=len(bad), prefix=bad[:16]), self.assertRaises(Invalid):
                reduce_prompt(io.BytesIO(bad))

    def test_full_match_and_descriptive_controls(self):
        s = Series()
        p = PROMPT.copy()
        p[0] = J
        self.assertFalse(add(s, 'D1'))
        self.assertFalse(add(s, 'D2', p=p))
        for label in ORDER[2:-1]:
            self.assertFalse(add(s, label))
        self.assertTrue(add(s, 'A3'))
        out = s.result()
        self.assertEqual(set(out), {'status', 'stopped', 'comparisons', 'expert_slots'})
        self.assertEqual((out['status'], out['stopped']), ('matched', None))
        self.assertEqual(out['comparisons']['D1:D2']['prompt'], dict(count=1, first=0))
        self.assertEqual(set(out['comparisons']), {'D1:D2', 'D1:A1', 'A1:A2', 'A1:B1', 'A1:B2', 'A1:A3'})
        with self.assertRaises(Invalid):
            add(s, 'A3')

    def test_no_exposure_each_control(self):
        for unexposed in ('D1', 'D2'):
            s = Series()
            for label in ORDER[:4]:
                stop = add(s, label, cpu=0 if label == unexposed else None)
            self.assertTrue(stop)
            self.assertEqual((s.result()['status'], s.result()['stopped']), ('no_exposure', 'A2'))
            with self.assertRaises(Invalid):
                add(s, 'B1')

    def test_stop_at_first_mismatch(self):
        for target in ('A2', 'B1', 'B2', 'A3'):
            s = Series()
            for label in ORDER:
                p = PROMPT.copy()
                if label == target:
                    p[191] = J
                stop = add(s, label, p=p)
                if label == target:
                    self.assertTrue(stop)
                    break
                self.assertFalse(stop)
            result = s.result()
            self.assertEqual((result['status'], result['stopped']), ('mismatch', target))
            self.assertEqual(result['comparisons']['A1:' + target]['prompt'], dict(count=1, first=191))

    def test_verifier_fields_and_choice_categories(self):
        for kind in ('layer', 'logits', 'choice', 'matched', 'would_accept'):
            s = Series()
            for label in ORDER[:3]:
                add(s, label)
            r = receipt()
            w = r['windows'][2]
            if kind == 'layer':
                w['rows'][0]['layer_sha256'][3] = J
            elif kind == 'logits':
                w['rows'][0]['logits_sha256'] = J
            elif kind == 'choice':
                w['rows'][0]['pick_sha256'] = J
                w['rows'][4]['pick_sha256'] = J
            else:
                w[kind] = 1
                r[kind] = 1
            self.assertTrue(add(s, 'A2', r=r))
            c = s.result()['comparisons']['A1:A2']
            self.assertFalse(c['same'])
            self.assertGreater(c['verifier']['counts'][kind], 0)
            if kind == 'choice':
                self.assertEqual(c['choices'], dict(committed=1, rejected=1))

    def test_invalid_inputs_and_order(self):
        s = Series()
        with self.assertRaises(Invalid):
            s.result()
        with self.assertRaises(Invalid):
            add(s, 'D2')
        for bad in ([H] * 191, [H] * 191 + ['Z' * 64], [H] * 191 + [None]):
            with self.assertRaises(Invalid):
                add(s, 'D1', p=bad)
        for key, value in (('tokens', 191), ('chunks', 0), ('cpu', True), ('mode', 'off'), ('dma', -1)):
            x = proof('D1')
            x['prefill'][key] = value
            with self.assertRaises(Invalid):
                s.add('D1', PROMPT, receipt(), x)
        add(s, 'D1')
        with self.assertRaises(Invalid):
            add(s, 'D2', slots=43)
        add(s, 'D2')
        with self.assertRaises(Invalid):
            add(s, 'A1', cpu=1)
        r = receipt()
        r['windows'][0]['rows'][0]['input_sha256'] = J
        with self.assertRaises(Invalid):
            add(s, 'A1', r=r)
        r = receipt()
        r['windows'][0]['input_sha256'] = J
        with self.assertRaises(Invalid):
            add(s, 'A1', r=r)
        r = receipt()
        del r['windows'][0]['rows'][0]['pick_sha256']
        with self.assertRaises(Invalid):
            add(s, 'A1', r=r)
        self.assertFalse(add(s, 'A1'))

    def test_inputs_cannot_be_mutated_after_add(self):
        s = Series()
        p, r = PROMPT.copy(), receipt()
        s.add('D1', p, r, proof('D1'))
        p[0] = J
        r['windows'][0]['rows'][0]['pick_sha256'] = J
        add(s, 'D2')
        add(s, 'A1')
        add(s, 'A2')
        for label in ('B1', 'B2', 'A3'):
            add(s, label)
        out = s.result()
        self.assertTrue(out['comparisons']['D1:D2']['same'])
        out['comparisons'].clear()
        self.assertTrue(s.result()['comparisons'])


if __name__ == '__main__':
    unittest.main()

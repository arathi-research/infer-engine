from copy import deepcopy
from hashlib import sha256
from struct import pack
from tempfile import TemporaryFile
import unittest

from deep256_campaign_guard import digest
from deep256_verifier_rows import Invalid, compare, reduce_rows, schedule, validate

PROMPT = list(range(193))
TEACHER = list(range(300, 311)) + [248046]
CELL = 2048 * 4
LOGITS = 248320 * 4
TAP_ROW = 8 + 39 * CELL
TAP_HEADER = 16 + 39 * 4


class VerifierRows(unittest.TestCase):
    def fixture(self, prefix=0):
        rows = self.enterContext(TemporaryFile())
        taps = self.enterContext(TemporaryFile())
        plan = schedule(PROMPT, TEACHER)
        rows.write(pack('<4sIII', b'FVR1', 193, len(TEACHER), 248320))
        taps.write(pack('<4siii39i', b'STAP', 1, 2048, 39, *reversed(range(39))))
        for p in range(192-prefix, 192):
            taps.write(pack('<ii', p, PROMPT[p]))
            taps.write(bytes(39*CELL))
        q = 0
        for w in plan:
            rows.write(pack('<IIII', w['i'], w['p'], w['t'], w['k']))
            for j, token in enumerate(w['inputs']):
                pick = TEACHER[q+j] if q+j < len(TEACHER) else 0
                rows.write(pack('<ii', token, pick))
                rows.write(bytes(LOGITS))
                taps.write(pack('<ii', w['p']+j, token))
                taps.write(bytes(39*CELL))
            q += w['k']
        rows.write(pack('<4sII', b'DONE', len(plan), q))
        return rows, taps, plan

    def shape(self, plan):
        return [dict(i=w['i'], p=w['p'], t=w['t'], k=w['k'], input_sha256=digest(w['inputs'])) for w in plan]

    def test_schedule_and_full_reduction(self):
        rows, taps, plan = self.fixture(prefix=2)
        self.assertEqual([(w['p'], w['t'], w['k']) for w in plan],
                         [(192, 1, 1), (193, 6, 6), (199, 6, 3), (202, 6, 2)])
        self.assertEqual(plan[2]['inputs'][3], TEACHER[9]+1)
        self.assertEqual(plan[-1]['inputs'][-1], TEACHER[0])
        result = reduce_rows(rows, taps, 0, PROMPT, TEACHER)
        validate(result, self.shape(plan))
        self.assertEqual(result['matched'], 12)
        self.assertEqual(result['would_accept'], 5+2+2)
        self.assertEqual(result['windows'][0]['rows'][0]['logits_sha256'], sha256(bytes(LOGITS)).hexdigest())
        self.assertTrue(compare(result, deepcopy(result))['same'])
        self.assertNotIn(str(TEACHER[-1]), str(result))

    def test_timer_reads_every_logit_but_cannot_supply_a_layer_comparison(self):
        rows, taps, plan = self.fixture()
        full = reduce_rows(rows, taps, 0, PROMPT, TEACHER)
        untapped = reduce_rows(rows, None, None, PROMPT, TEACHER)
        with self.assertRaises(Invalid):
            compare(untapped, full)
        with self.assertRaises(Invalid):
            validate(full, self.shape(plan), tapped=False)
        with self.assertRaises(Invalid):
            reduce_rows(rows, None, 0, PROMPT, TEACHER)
        for w in full['windows']:
            for entry in w['rows']:
                del entry['layer_sha256']
        full['version'] = 2
        self.assertEqual(full, untapped)
        rows.seek(-20, 2)  # last FP32 value of the last, rejected slot
        rows.write(pack('<f', float('inf')))
        with self.assertRaises(Invalid):
            reduce_rows(rows, None, None, PROMPT, TEACHER)

    def test_mutated_capture_is_rejected(self):
        rows, taps, plan = self.fixture(prefix=1)
        cases = [(rows, 0, b'BAD!'), (rows, 16, pack('<I', 4)),
                 (rows, 32, pack('<i', -1)), (rows, 40, pack('<f', float('nan'))),
                 (taps, 4, pack('<i', 2)), (taps, TAP_HEADER, pack('<i', 99)),
                 (taps, TAP_HEADER+TAP_ROW+4, pack('<i', 1)),
                 (taps, TAP_HEADER+TAP_ROW+8, pack('<f', float('inf')))]
        for stream, offset, change in cases:
            with self.subTest(offset=offset, change=change):
                stream.seek(offset)
                original = stream.read(len(change))
                stream.seek(offset)
                stream.write(change)
                with self.assertRaises(Invalid):
                    reduce_rows(rows, taps, 0, PROMPT, TEACHER)
                stream.seek(offset)
                stream.write(original)
        rows.seek(0, 2)
        rows.write(b'x')
        with self.assertRaises(Invalid):
            reduce_rows(rows, taps, 0, PROMPT, TEACHER)

    def test_receipt_validation_and_first_mismatch(self):
        rows, taps, plan = self.fixture()
        base = reduce_rows(rows, taps, 0, PROMPT, TEACHER)
        other = deepcopy(base)
        h = digest('changed')
        other['windows'][1]['rows'][2]['layer_sha256'][3] = h
        other['windows'][1]['rows'][2]['logits_sha256'] = h
        other['windows'][1]['rows'][2]['pick_sha256'] = h
        result = compare(base, other)
        self.assertEqual(result['first'], dict(kind='layer', window=1, row=2, position=195, layer=3))
        self.assertEqual((result['counts']['layer'], result['counts']['logits'], result['counts']['choice']), (1, 1, 1))
        for field, kind in (('logits_sha256', 'logits'), ('pick_sha256', 'choice')):
            changed = deepcopy(base)
            changed['windows'][0]['rows'][0][field] = h
            self.assertEqual(compare(base, changed)['first']['kind'], kind)
        for mutation in ('hash', 'count', 'shape', 'extra'):
            bad = deepcopy(base)
            if mutation == 'hash':
                bad['windows'][0]['rows'][0]['layer_sha256'][0] = 'x'
            elif mutation == 'count':
                bad['matched'] += 1
            elif mutation == 'shape':
                bad['windows'][1]['p'] += 1
            else:
                bad['windows'][0]['token'] = 1
            with self.subTest(mutation=mutation), self.assertRaises(Invalid):
                validate(bad, self.shape(plan))

    def test_invalid_recipe(self):
        for prompt, teacher in ((PROMPT[:-1], TEACHER), (PROMPT, TEACHER[:-1]),
                                (PROMPT, [True]*11+[248046]), (PROMPT, [248044]*11+[248046])):
            with self.assertRaises(Invalid):
                schedule(prompt, teacher)


if __name__ == '__main__':
    unittest.main()

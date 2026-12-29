import unittest

import deep256_step_score as s
from deep256_panel import Invalid


def shape():
    positions = []
    p = 192
    for i, k in enumerate([1, *([6, 3]*6), 6, 2]):
        positions.append(dict(i=i, p=p, t=1 if i == 0 else 6, k=k, input_sha256='a'*64))
        p += k
    return positions


def wire(label, value=1000000, *, windows=None):
    lines = []
    probe = int(label.endswith('3'))
    for row in shape() if windows is None else windows:
        i, p, t, k = (row[x] for x in ('i', 'p', 't', 'k'))
        lines.append(f'deep256 fixed: begin {i} {p} {t}')
        lines.append(f'deep256 step: {i} {t} {label[0]} {value} {100 if t == 6 else 0} {10 if t == 6 else 0} {probe}')
        if probe and t == 6:
            base = i*10000
            for j in range(110):
                # Crossing intervals: [base, base+100] and [base+50, base+150].
                start = base + (j % 2)*50
                lines.append(f'deep256 span: {i} {j} {512 if j < 100 else 8192} {start} {start+100}')
        lines.append(f'deep256 fixed: commit {i} {k}')
    return '\n'.join(lines)


def arms(a=1000000, b=900000, a2=None, b2=None):
    vals = {'A1': a, 'A2': a if a2 is None else a2, 'B1': b,
            'B2': b if b2 is None else b2, 'A3': a, 'B3': b}
    return {label: s.parse(wire(label, vals[label]), shape(), label) for label in s.ORDER}


class WireTests(unittest.TestCase):
    def test_crossing_union_and_overlap(self):
        result = s.parse(wire('A3'), shape(), 'A3')
        summary = result['spans']
        self.assertEqual(summary['windows'][0]['union_ns'], 150)
        self.assertEqual(summary['windows'][0]['overlap_ns'], 11000-150)
        self.assertEqual(summary['widths']['512']['sum_ns'], 14*100*100)
        self.assertEqual(summary['coverage'], 14*150/(14*1000000))
        self.assertEqual(result['projections'], 14)

    def test_reject_wire_mutations(self):
        text = wire('A3')
        bad = [text.replace('deep256 step: 0 1 A', 'deep256 step: 0 1 B', 1),
               text.replace('deep256 span: 1 1 512', 'deep256 span: 1 0 512', 1),
               text.replace('deep256 span: 1 0 512 10000 10100', 'deep256 span: 1 0 512 10000 10000', 1),
               text.replace('deep256 span: 2 0 512 20000 20100', 'deep256 span: 2 0 512 1 101', 1),
               text.replace('deep256 fixed: commit 0 1', 'deep256 fixed: commit 0 1\ndeep256 step: error', 1),
               text + '\ndeep256 cta256: error',
               text.replace('deep256 fixed: commit 0 1\n', '', 1),
               text.replace('deep256 span: 1 0 512', 'deep256 span: 1 0 8192', 1),
               text.replace('deep256 step: 0 1 A 1000000 0 0 1', 'deep256 step: 0 1 A 0 0 0 1', 1),
               text.replace('deep256 fixed: begin 0 192 1', 'deep256 fixed: begin 0 192 1 extra', 1)]
        for value in bad:
            with self.subTest(value=value[:100]), self.assertRaises(Invalid):
                s.parse(value, shape(), 'A3')

    def test_untagged_interleaving_and_probe_required(self):
        text = wire('B1').replace('\n', '\nordinary log\n', 1)
        self.assertEqual(s.parse(text, shape(), 'B1')['projections'], 14)
        with self.assertRaises(Invalid):
            s.parse(wire('B1'), shape(), 'B3')


class ScoreTests(unittest.TestCase):
    def test_lead_and_diagnostic_ignored(self):
        x = arms()
        x['A3'] = s.parse(wire('A3', 3000000), shape(), 'A3')
        self.assertTrue(s.score(x)['lead'])
        x['B2']['ns'][2:] = [990000]*13
        result = s.score(x)
        self.assertFalse(result['lead'])
        self.assertFalse(result['candidates']['B2']['gates']['five_percent'])

    def test_probe_intervals_must_match_their_host_receipt(self):
        x = arms()
        x['B3']['ns'][2] += 1
        with self.assertRaises(Invalid):
            s.score(x)

    def test_drift_reversal(self):
        result = s.score(arms(a=1000000, a2=1100000, b=940000))
        self.assertTrue(result['candidates']['B1']['gates']['five_percent'])
        self.assertFalse(result['candidates']['B1']['gates']['above_drift'])
        self.assertFalse(result['lead'])

    def test_warm_and_secondary_reversals(self):
        x = arms()
        for label in ('B1', 'B2'):
            x[label]['ns'][0] = 10000000
            x[label]['ns'][1] = 3000000
        result = s.score(x)
        self.assertTrue(result['candidates']['B1']['gates']['five_percent'])
        self.assertFalse(result['candidates']['B1']['gates']['all_t6_secondary'])
        self.assertFalse(result['lead'])

    def test_median_secondary_reversal(self):
        x = arms()
        for label in ('B1', 'B2'):
            x[label]['ns'][2:] = [100000]*6 + [1040000]*7
        result = s.score(x)
        self.assertTrue(result['candidates']['B1']['gates']['five_percent'])
        self.assertFalse(result['candidates']['B1']['gates']['median_secondary'])
        self.assertFalse(result['lead'])

    def test_bootstrap_paired_reversal(self):
        x = arms()
        # A favorable total hides a severe regression in a single paired window.
        for label in ('B1', 'B2'):
            x[label]['ns'][2:] = [400000]*12 + [5000000]
        result = s.score(x)
        self.assertTrue(result['candidates']['B1']['gates']['five_percent'])
        self.assertFalse(result['candidates']['B1']['gates']['paired_lower_above_one'])
        self.assertFalse(result['lead'])


if __name__ == '__main__':
    unittest.main()

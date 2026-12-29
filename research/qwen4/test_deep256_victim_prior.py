from pathlib import Path
import tempfile
import unittest

import deep256_host_mirror as mirror
from deep256_panel import Invalid
import deep256_victim_prior as victim
from test_deep256_adaptive_replay import bits, digest


def _fixture(first_usage=-0.0):
    n = mirror.PAIRS
    slots = [0, 1, 2, 3] + [-1]*(n-4)
    ram = [0]*4 + [1]*4 + [0]*(n-8)
    events = ['INIT 1 40 256 4 2 4 1060320051 1069547520 96 1']
    for tag, values in [('SLOTS', slots), ('RAM', ram), ('PIN', [0]*n),
                        ('USAGE', [bits(first_usage)] + [0]*(n-1))]:
        events.append(tag + ' ' + ' '.join(map(str, values)))
    swaps = {
        4: (4, 0), 8: (0, 4), 12: (4, 0), 16: (0, 4),
        20: (5, 1),  # Staged in the first writer group, published in the second.
        24: (4, 0),  # Third return for the same initially unbacked pair.
        28: (6, 2),  # Terminal transfer is staged but there is no final APPLY.
    }
    ordinal = rounds = 0
    pending = None

    def pre():
        nonlocal ordinal
        events.append(f'PRE {ordinal} {digest(slots)}')
        ordinal += 1

    for _ in range(7):
        pre()
    for request in range(24):
        events.extend((f'REQUEST {request}', 'DRAIN'))
        if pending is not None:
            entrant, slot = pending
            slots[entrant] = slot
            pending = None
            events.append('APPLY 1 0 1')
        if request == 0:
            for _ in range(3):
                pre()
        width = 4 if request == 0 else 2 if request == 23 else 1
        for _ in range(width):
            pre()
            rounds += 1
            events.append(f'DEC {rounds} 1')
            if rounds in swaps:
                entrant, old = swaps[rounds]
                slot = slots[old]
                events.extend((f'ROUND {rounds} 0 1 1', f'SWAP {entrant} {old} {slot} {bits(2)} 2'))
                pending = entrant, slot
                slots[old] = -1
        events.append(f'END {request} {319*width} {320*width} 0 {int(pending is not None)}')
    return ('\n'.join(events) + '\n').encode('ascii')


class VictimPriorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _fixture()
        cls.control, cls.timeline, cls.initial = mirror._replay(cls.raw, slots_expected=4)

    def test_charges_staging_keeps_publication_and_reuses_backing(self):
        blob = mirror.BLOB
        report = victim._compare(self.raw, self.control, self.timeline, self.initial, budget=2*blob-1)
        a, b = report['strata']
        warm, tool = report['warm'], report['terminal_tool']
        self.assertEqual([row['published_type2_exchanges'] for row in (warm, a, b, tool)], [0, 4, 2, 0])
        self.assertEqual([row['stock']['d2h_bytes'] for row in (warm, a, b, tool)], [blob, 4*blob, blob, blob])
        self.assertEqual([row['initial_cold_victim_d2h_bytes'] for row in (warm, a, b, tool)], [blob, blob, 0, blob])
        self.assertEqual([a['removable_d2h_bytes'], b['removable_d2h_bytes']], [2*blob, blob])
        self.assertEqual([row['arms']['least_used']['saved_d2h_bytes'] for row in (warm, a, b, tool)],
                         [blob, blob, blob, 0])
        self.assertEqual(a['arms']['least_used']['cold_victim_d2h_bytes'], blob)
        self.assertEqual(tool['arms']['evenly_spaced']['saved_d2h_bytes'], blob)
        self.assertEqual(a['public_103']['fifo_2_gib']['saved_d2h_bytes'], 3*blob)
        self.assertEqual(a['public_103']['initial_immutable_backing']['saved_d2h_bytes'], 4*blob)
        self.assertEqual(a['arms']['full_initial_backing']['saved_d2h_bytes'], 2*blob)
        self.assertEqual(a['arms']['least_used']['h2d_bytes'], a['stock']['h2d_bytes'])
        self.assertEqual(report['load_backing_bytes'], dict(least_used=blob, evenly_spaced=blob,
                                                          full_initial_backing=4*blob, pooled_writer_oracle=blob))
        self.assertEqual(report['usage_ties'], dict(unique_usage_values=1, cutoff_tie_candidates=4,
                                                    cutoff_tie_selected=1))
        self.assertFalse(report['screen'])

    def test_nonuniform_usage_loses_to_pooled_oracle(self):
        raw = _fixture(first_usage=1.0)
        control, timeline, initial = mirror._replay(raw, slots_expected=4)
        a, b = victim._compare(raw, control, timeline, initial, budget=mirror.BLOB)['strata']
        # Pair 1 now wins the load-time tie; pair 0 wins on hindsight writer frequency.
        self.assertEqual(a['arms']['least_used']['cold_victim_d2h_bytes'], 0)
        self.assertEqual(b['arms']['least_used']['saved_d2h_bytes'], 0)
        self.assertEqual(a['arms']['pooled_writer_oracle']['cold_victim_d2h_bytes'], mirror.BLOB)
        self.assertEqual(b['arms']['pooled_writer_oracle']['saved_d2h_bytes'], mirror.BLOB)

    def test_screen_requires_coverage_in_each_writer_group(self):
        report = victim._compare(self.raw, self.control, self.timeline, self.initial, budget=2*mirror.BLOB)
        self.assertTrue(report['screen'])
        self.assertEqual([row['arms']['least_used']['d2h_bytes'] for row in report['strata']], [2*mirror.BLOB, 0])

    def test_rejects_control_drift(self):
        warm, a, b, tool = self.control
        with self.assertRaisesRegex(Invalid, 'public 103'):
            victim._compare(self.raw, (warm, dict(a, forced_landings=a['forced_landings']-1), b, tool),
                            self.timeline, self.initial)
        with self.assertRaisesRegex(Invalid, 'public 103'):
            victim._compare(self.raw, self.control, dict(self.timeline, applied_swaps=0), self.initial)

    def test_study_rejects_unpinned_bytes_before_decoding(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            path = source/'comparison'/mirror.ARM/mirror.EVENTS
            path.parent.mkdir(parents=True)
            path.write_bytes(b'\x00')
            with self.assertRaisesRegex(Invalid, 'changed .*trace'):
                victim.study(source)


if __name__ == '__main__':
    unittest.main()

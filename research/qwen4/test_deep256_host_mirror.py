from pathlib import Path
import tempfile
import unittest

import deep256_host_mirror as mirror
from deep256_panel import Invalid
from test_deep256_adaptive_replay import bits, digest


def _fixture():
    n = mirror.PAIRS
    slots = [0, 1, 2] + [-1]*(n-3)
    ram = [0, 1, 0, 1, 1, 1, 1] + [0]*(n-7)
    events = ['INIT 1 40 256 3 2 4 1060320051 1069547520 96 1']
    events += [tag + ' ' + ' '.join(map(str, values))
               for tag, values in [('SLOTS', slots), ('RAM', ram), ('PIN', [0]*n), ('USAGE', [0]*n)]]
    swaps = {
        4: [(5, 2, 2, 2)],                  # Cold victim; entrant can retain its original host copy.
        8: [(3, 5, 2, 2), (6, 1, 1, 1), (4, 0, 0, 0)],
        12: [(5, 3, 2, 2), (1, 6, 1, 1)],  # Expert 6 was already backed and stays so after round 8.
        32: [(4, 5, 2, 2)],                # Terminal request leaves this pending.
    }
    ordinal = rounds = age = 0
    pending = []

    def pre():
        nonlocal ordinal
        events.append(f'PRE {ordinal} {digest(slots)}')
        ordinal += 1

    def apply(forced):
        nonlocal age
        events.append(f'APPLY {forced} {age} {len(pending)}')
        for entrant, slot in pending:
            slots[entrant] = slot
        pending.clear()
        age = 0

    for _ in range(7):
        pre()
    for request in range(24):
        events.extend((f'REQUEST {request}', 'DRAIN'))
        if pending:
            apply(1)
        if request == 0:
            for _ in range(3):
                pre()
        width = 6 if request == 0 else 4 if request == 23 else 1
        for _ in range(width):
            if pending:
                age += 1
                if age == 2:
                    apply(0)
            pre()
            rounds += 1
            events.append(f'DEC {rounds} 1')
            if rounds % 4 == 0 and not pending:
                picks = swaps.get(rounds, ())
                events.append(f'ROUND {rounds} 0 {len(picks)} {sum(bool(s[-1]) for s in picks)}')
                for entrant, victim, slot, kind in picks:
                    events.append(f'SWAP {entrant} {victim} {slot} {bits(2)} {kind}')
                    if kind:
                        slots[victim] = -1
                        pending.append((entrant, slot))
        events.append(f'END {request} {319*width} {320*width} 0 {len(pending)}')
    return ('\n'.join(events) + '\n').encode('ascii')


class HostMirrorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _fixture()

    def test_exact_transfers_and_publication_across_sections(self):
        (warm, a, b, tool), timeline, preload = mirror._replay(self.raw, slots_expected=3)
        blob = mirror.BLOB
        self.assertEqual(preload, 2*blob)
        self.assertEqual(warm['stock']['d2h_bytes'], blob)
        self.assertEqual(warm['initial_cold_victim_d2h_bytes'], blob)
        self.assertEqual(warm['full_table']['d2h_bytes'], blob)
        self.assertEqual(warm['initial_immutable_backing']['d2h_bytes'], 0)
        self.assertEqual(warm['forced_landings'], 0)
        self.assertEqual(a['selected_by_kind'], [1, 2, 2])
        self.assertEqual(a['stock'], dict(h2d_bytes=4*blob, d2h_bytes=2*blob, total_bytes=6*blob))
        self.assertEqual(a['fifo_2_gib']['h2d_bytes'], 4*blob)
        self.assertEqual(a['fifo_2_gib']['d2h_bytes'], 0)
        self.assertEqual(a['fifo_2_gib']['start_retained_bytes'], blob)
        self.assertEqual(a['fifo_2_gib']['peak_retained_bytes'], blob)
        self.assertEqual(a['forced_landings'], 2)
        self.assertEqual(b['full_table']['start_retained_bytes'], blob)
        self.assertEqual(tool['stock']['d2h_bytes'], blob)
        self.assertEqual(tool['full_table']['d2h_bytes'], 0)
        self.assertEqual(tool['landings'], 0)
        self.assertEqual(timeline['staged_swaps'], 6)
        self.assertEqual(timeline['applied_swaps'], 5)
        self.assertEqual(timeline['pending_swaps'], 1)

    def test_fifo_reads_do_not_refresh_and_stock_backing_frees_capacity(self):
        arm = mirror._Mirror(2)
        arm.apply(3, 10)
        arm.apply(4, 11)
        self.assertTrue(arm.has(3))
        arm.apply(5, 12)
        self.assertFalse(arm.has(3))
        self.assertTrue(arm.has(4))
        arm.apply(6, 5)
        self.assertFalse(arm.has(5))
        self.assertTrue(arm.has(4))
        self.assertTrue(arm.has(6))
        self.assertEqual(arm.retained(), 2*mirror.BLOB)

    def test_rejects_bad_ram_slot_landing_and_tail(self):
        for malformed in (
            self.raw.replace(b'RAM 0 1 0 1 1 1 1 ', b'RAM 0 1 0 1 1 1 0 ', 1),
            self.raw.replace(b'SWAP 5 2 2 ', b'SWAP 5 2 1 ', 1),
            self.raw.replace(b'APPLY 0 2 1\n', b'APPLY 0 1 1\n', 1),
            self.raw + b'DRAIN\nAPPLY 1 0 1\n',
        ):
            with self.assertRaises(Invalid):
                mirror._replay(malformed, slots_expected=3)

    def test_screen_requires_ten_percent_on_both_directions_combined(self):
        section = dict(stock=dict(h2d_bytes=60, d2h_bytes=40, total_bytes=100),
                       fifo_2_gib=dict(h2d_bytes=60, d2h_bytes=30, total_bytes=90))
        self.assertTrue(mirror._passes(section))
        self.assertFalse(mirror._passes(dict(section, fifo_2_gib=dict(h2d_bytes=60, d2h_bytes=31, total_bytes=91))))
        self.assertFalse(mirror._passes(dict(section, fifo_2_gib=dict(h2d_bytes=61, d2h_bytes=0, total_bytes=61))))

    def test_rejects_unpinned_trace_before_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            path = source/'comparison'/mirror.ARM/mirror.EVENTS
            path.parent.mkdir(parents=True)
            path.write_bytes(self.raw)
            with self.assertRaisesRegex(Invalid, 'changed mirror trace'):
                mirror.study(source)


if __name__ == '__main__':
    unittest.main()

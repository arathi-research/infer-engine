import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import deep256_campaign as campaign
import deep256_campaign_guard as guard
from deep256_panel import Invalid
import deep256_route_stream as routes
from test_deep256_route_boundaries import _offsets, _panel


def _events(shapes):
    start = 'INIT 1 40 256 9400 2 4 1060320051 1069547520 96 96\n'
    start += ''.join(tag+' 0'*10240+'\n' for tag in ('SLOTS', 'RAM', 'PIN', 'USAGE'))
    chunks = [(start + ''.join(f'PRE {i} 3\n' for i in range(7))).encode()]
    seq, step = 7, 0
    for i, shape in enumerate(shapes):
        block = f'REQUEST {i}\nDRAIN\n'
        if i == 0:
            block += 'PRE 7 3\nPRE 8 3\nPRE 9 3\n'
            seq += 3
        if i == 1:
            block += 'APPLY 1 0 1\n'
        for width in shape:
            step += 1
            block += f'PRE {seq} 3\nDEC {step} {width}\n'
            seq += 1
        if i == 0:
            block += 'ROUND 1 99 1 1\nSWAP 10 11 12 1069547520 2\n'
        misses = 7 if i == 0 else 6 if i == 23 else (i-1) % 6
        hits = 40*(8-misses)*sum(shape)
        block += f'END {i} {hits} {320*sum(shape)} 0 {int(i == 0)}\n'
        chunks.append(block.encode())
    return chunks


class RouteStreamTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'comparison'/'trace'
        self.folder.mkdir(parents=True)
        writers = [(1,), (1, 12)] + [(1,)]*20
        rows, self.chunks = _panel(warm=(1,), writers=writers, tool=(1,))
        # Distinguish the second physical group from the first without changing the counters.
        lines = self.chunks[3].splitlines(keepends=True)
        lines[41] = lines[41].replace(b'0:6:0 1:6:1', b'9:6:0 1:6:1')
        self.chunks[3] = b''.join(lines)
        for row, name in zip(rows, ['warm', *(t.name for t in campaign.tasks()), 'tool'], strict=True):
            row.update(name=name, cached=0)
        self.events = _events([(1,), *writers, (1,)])
        self.panel = dict(warm=rows[0], cases=rows[1:-1], tool=rows[-1], route_offsets=_offsets(self.chunks),
                          event_offsets=_offsets(self.events))
        self.enterContext(patch.object(routes, '_TOTALS', (960, 7680, 10880, 800)))
        self.enterContext(patch.object(routes, '_CPU', ((1520, 1920), (600, 600))))

    def seal(self):
        raw = {'panel.json': json.dumps(self.panel).encode(), 'routes.dump': b''.join(self.chunks),
               'routes.dump.events': b''.join(self.events)}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
        receipt = dict(panel_sha256=guard.digest(self.panel), passed=False, dump_sha256=hashes['routes.dump'],
                       events_sha256=hashes['routes.dump.events'], dump_bytes=len(raw['routes.dump']),
                       events_bytes=len(raw['routes.dump.events']))
        raw['trace.json'] = json.dumps(receipt).encode()
        hashes['trace.json'] = hashlib.sha256(raw['trace.json']).hexdigest()
        for name, data in raw.items():
            (self.folder/name).write_bytes(data)
        self.enterContext(patch.object(routes, 'SHA256', hashes))

    def test_only_writers_in_physical_order(self):
        self.seal()
        batches = tuple(routes.batches(self.root))
        self.assertEqual([len(batch) for batch in batches], [40, 120]+[40]*20)
        self.assertEqual([layer for layer, _ in batches[1]], list(range(40))+[i//2 for i in range(80)])
        a, b = batches[1][40:42]
        self.assertEqual(a[1], tuple((i, 6, i != 0) for i in range(8)))
        self.assertEqual(b[1], ((9, 6, False), *a[1][1:]))
        self.assertIs(b[1][0][2], False)
        self.assertIs(b[1][1][2], True)
        self.assertTrue(all(hit for _, jobs in batches[0] for _, _, hit in jobs))
        self.assertEqual(sum(not hit for _, jobs in batches[-1] for _, _, hit in jobs), 120)

    def test_rejects_byte_drift_in_each_input(self):
        self.seal()
        for name in routes.SHA256:
            with self.subTest(name=name):
                path = self.folder/name
                data = path.read_bytes()
                path.write_bytes(data+b' ' if name.endswith('.json') else b'X'+data[1:])
                with self.assertRaises(Invalid):
                    next(routes.batches(self.root))
                path.write_bytes(data)

    def test_rejects_reordered_writers_and_inexact_flush(self):
        cases = self.panel['cases']
        cases[2], cases[3] = cases[3], cases[2]
        self.seal()
        with self.assertRaises(Invalid):
            tuple(routes.batches(self.root))
        cases[2], cases[3] = cases[3], cases[2]
        self.panel['route_offsets'][3] -= 1
        self.seal()
        with self.assertRaises(Invalid):
            tuple(routes.batches(self.root))

    def test_rejects_skipped_expert_or_missing_split_half(self):
        original = self.chunks[3]
        for old, new in ((b'1:6:1', b'1:6:2'), (b'0 6 8 1 | 9:', b'1 6 8 1 | 9:')):
            with self.subTest(old=old):
                self.chunks[3] = original.replace(old, new, 1)
                self.seal()
                with self.assertRaises(Invalid):
                    tuple(routes.batches(self.root))

    def test_no_cross_stratum_compensation_or_unmatched_tool_counter(self):
        self.seal()
        with patch.object(routes, '_CPU', ((1519, 1920), (601, 600))), self.assertRaises(Invalid):
            tuple(routes.batches(self.root))
        self.events[-1] = self.events[-1].replace(b'END 23 80 ', b'END 23 81 ')
        self.seal()
        with self.assertRaises(Invalid):
            tuple(routes.batches(self.root))


if __name__ == '__main__':
    unittest.main()

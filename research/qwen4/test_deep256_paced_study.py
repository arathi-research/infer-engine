import json
from ipaddress import IPv4Address
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deep256_panel import Invalid
import deep256_paced_study as paced
from test_deep256_pool_study import fixture, LLC


def frames():
    rows, manifest = fixture()
    for row in rows:
        for frame in row['cases'].values():
            hot = sum(frame['recent_rows'][1:])
            frame['hot_age'] = [hot, 0, 0]
    return rows, manifest


def thermal():
    result = []
    def add(event, ns, value):
        result.append(dict(event=event, ns=ns, value=value, max=80000))
    add('guard', 1, 65000)
    add('candidate', 2, 60001)
    ns = 3
    for phase in ('check', 'measure'):
        for _ in range(3):
            add('candidate', ns, 60000)
            add('parity', ns+1, 60000)
            ns += 2
        if phase == 'check':
            add('checked', ns, 0)
            ns += 1
    for _ in range(17):
        for _ in range(5):
            add('candidate', ns, 60000)
            add('wake', ns+1, 60000)
            ns += 2
        add('cool', ns, 0)
        ns += 100000000
    add('finish', ns, 0)
    return result


class Paced(unittest.TestCase):
    def receipt(self, rows):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'thermal.jsonl'
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with patch.object(paced.pool, 'CALLS', {'one': 1}):
                paced.validate_thermal(path)

    def test_only_complete_attested_monitoring_pairs_are_idle(self):
        loop = IPv4Address('127.0.0.1')
        worker, reader = (101, '/worker'), (102, '/monitor')
        def socket(local, peer, owner):
            return SimpleNamespace(key=((loop, local), (loop, peer)), state='ESTAB', uid=os.getuid(),
                                   owners=((owner[0], 7),), group=owner[1], inode=local, cookie=peer,
                                   evidence='reported')
        a, b = socket(8080, 40000, worker), socket(40000, 8080, reader)
        self.assertEqual(paced.scrapes([a, b], worker, {reader}), 1)
        for bad in ([a], [b], [a, b, b], [a, b, socket(8090, 40101, reader)],
                    [a, socket(40000, 8080, (103, '/monitor'))],
                    [a, socket(40000, 8080, (102, '/another'))],
                    [a, socket(40001, 8080, reader)]):
            with self.assertRaises(Invalid):
                paced.scrapes(bad, worker, {reader})
        b.owners += ((103, 8),)
        with self.assertRaises(Invalid):
            paced.scrapes([a, b], worker, {reader})

    def test_hot_ranges_are_reconciled_without_changing_score(self):
        rows, manifest = frames()
        report = paced.score(rows, LLC, manifest)
        self.assertEqual(report['selection'], 'recent')
        self.assertEqual(report['hot_age']['warm1'], rows[1]['cases']['warm1']['hot_age'])
        rows[1]['cases']['warm1']['hot_age'][0] += 1
        with self.assertRaises(Invalid):
            paced.score(rows, LLC, manifest)

    def test_invalid_partial_frame_never_scores(self):
        rows, manifest = frames()
        rows[1]['cases']['early']['samples'].pop()
        with self.assertRaises(Invalid):
            paced.score(rows, LLC, manifest)

    def test_boundary_and_rejected_reading_are_retained(self):
        rows = thermal()
        self.receipt(rows)
        rows[2]['value'] = rows[3]['value'] = 60001
        with self.assertRaises(Invalid):
            self.receipt(rows)

    def test_missing_cooldown_or_stale_wake_is_rejected(self):
        for mutation in ('short', 'missing', 'stale', 'max'):
            rows = thermal()
            if mutation == 'short':
                rows[-1]['ns'] -= 1
            elif mutation == 'missing':
                rows.pop(-2)
            elif mutation == 'stale':
                next(row for row in rows if row['event'] == 'wake')['value'] -= 1
            else:
                rows[0]['value'] = 80000
            with self.subTest(mutation=mutation), self.assertRaises(Invalid):
                self.receipt(rows)

    def test_extra_timing_replacing_parity_or_missing_final_receipt_rejects(self):
        rows = thermal()
        with self.assertRaises(Invalid):
            self.receipt(rows[:-1])
        rows[3]['event'] = 'wake'
        with self.assertRaises(Invalid):
            self.receipt(rows)


if __name__ == '__main__':
    unittest.main()

import unittest

from deep256_agent_clients import check, occupancy


class ClientTest(unittest.TestCase):
    def test_inventory_must_be_a_subset_of_owned_connections(self):
        first = 'ESTAB 0 0 127.0.0.1:8080 127.0.0.1:30001'
        second = 'CLOSE-WAIT 1 0 127.0.0.1:8080 127.0.0.1:30002'
        both = first + '\n' + second + '\n'
        ports = frozenset((30001, 30002))
        check('')
        check(first, 30001)
        check(first, frozenset((30001,)))
        check(second, ports)
        check(both, ports)
        for owner in (None, frozenset(), 30001, frozenset((30002,))):
            with self.subTest(owner=owner), self.assertRaises(RuntimeError):
                check(both, owner)
        for extra in (first, 'ESTAB 0 0', second.replace('30002', '30003'),
                      second.replace('8080', '8090'), second.replace('8080', '18080'),
                      second.replace('127.0.0.1:8080', '127.0.0.2:8080'),
                      second.replace('127.0.0.1:30002', '192.0.2.1:30002')):
            with self.subTest(extra=extra), self.assertRaises(RuntimeError):
                check(first + '\n' + extra, ports)

    def test_invalid_ownership_cannot_whitelist_a_matching_port(self):
        client = 'ESTAB 0 0 127.0.0.1:8080 127.0.0.1:1'
        for owner in (True, '1', 1.0, [1], {1}, frozenset((True,)), frozenset((1, False)),
                      frozenset((1, 0)), frozenset((1, 65536)), frozenset((1, 2, 3))):
            with self.subTest(owner=owner), self.assertRaises(RuntimeError):
                check(client, owner)


def launch(at, slot, task):
    return f'{at} I slot launch_slot_: id  {slot} | task {task} | processing task, is_child = 0'


def release(at, slot, task):
    return f'{at} I slot      release: id  {slot} | task {task} | stop processing: n_tokens = 23, truncated = 0'


class OccupancyTest(unittest.TestCase):
    def test_queued_requests_and_touching_intervals_are_not_overlap(self):
        report = occupancy('\n'.join((launch('0.22.561.945', 0, 1), 'request queued',
                                      launch('0.23.127.715', 1, 2), release('0.23.127.715', 0, 1),
                                      release('0.24.127.715', 1, 2))))
        self.assertTrue(report['complete'])
        self.assertEqual(report['tasks'], [dict(slot=0, task=1, elapsed_s=0.56577),
                                           dict(slot=1, task=2, elapsed_s=1.0)])
        self.assertEqual(report['peak_active'], 1)
        self.assertEqual(report['overlap_s'], 0)
        self.assertEqual(report['pairs'], [])

    def test_intersections_across_minute_rollover_and_slot_reuse(self):
        report = occupancy('\n'.join((launch('0.58.500.000', 0, 1), launch('0.59.750.000', 1, 5),
                                      release('1.00.125.000', 1, 5), 'unrelated private text',
                                      launch('1.00.250.000', 1, 9), release('1.01.000.000', 0, 1),
                                      release('1.02.250.000', 1, 9))))
        self.assertTrue(report['complete'])
        self.assertEqual(report['tasks'], [dict(slot=0, task=1, elapsed_s=2.5),
                                           dict(slot=1, task=5, elapsed_s=0.375),
                                           dict(slot=1, task=9, elapsed_s=2.0)])
        self.assertEqual(report['peak_active'], 2)
        self.assertEqual(report['overlap_s'], 1.125)
        self.assertEqual(report['pairs'], [dict(tasks=[1, 5], overlap_s=0.375),
                                           dict(tasks=[1, 9], overlap_s=0.75)])
        self.assertIsNone(report['kernel_overlap'])
        self.assertNotIn('private', str(report))

    def test_missing_or_inconsistent_evidence_invalidates_even_a_complete_prefix(self):
        start = launch('0.01.000.000', 0, 1)
        other = launch('0.02.000.000', 1, 2)
        end = release('0.03.000.000', 0, 1)
        done = release('0.04.000.000', 1, 2)
        valid = '\n'.join((start, other, end, done))
        for log in ('', 'request queued', end, valid + '\n' + launch('0.05.000.000', 0, 3),
                    valid + '\n' + done, valid + '\n' + 'slot launch_slot_: malformed',
                    valid.replace('0.02.', '0.60.'), valid.replace('0.02.', '0.00.'),
                    valid.replace('task 2', 'task 1'), valid.replace('id  1', 'id  0'),
                    valid.replace(end, release('0.03.000.000', 0, 2))):
            with self.subTest(log=log):
                report = occupancy(log)
                self.assertFalse(report['complete'])
                self.assertEqual(report['peak_active'], 0)
                self.assertEqual(report['overlap_s'], 0)
                self.assertEqual(report['pairs'], [])

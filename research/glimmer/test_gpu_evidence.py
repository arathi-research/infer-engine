import json
import tempfile
import unittest
from pathlib import Path

from gpu_evidence import summarize


def _line(at, slot, task, action, detail, level='I'):
    return f'{at} {level} slot {action:>12}: id {slot:2} | task {task} | {detail}\n'


def _start(at, slot, task, cached=0):
    def op(detail, level='I'):
        return _line(at, slot, task, 'operator()', detail, level)

    text = (_line(at, slot, -1, 'launch_slot_', 'sampler chain: private-chain')
            + _line(at, slot, -1, 'launch_slot_', 'sampler params: ')
            + _line(at, slot, task, 'launch_slot_', 'processing task, is_child = 0')
            + op('new prompt, n_ctx_slot = 262144, n_keep = 0, task.n_tokens = 95'))
    if cached == 94:
        text += op('need to evaluate at least 1 token for each active slot (n_past = 95, task.n_tokens() = 95)', 'W')
        text += op('n_past was set to 94', 'W')
    text += op(f'cached n_tokens = {cached}, memory_seq_rm [{cached}, end)')
    if cached < 91:
        text += op('cached n_tokens = 91, memory_seq_rm [91, end)')
    return text


def _end(at, slot, task, evaluated=95, speculative=False):
    def timing(detail):
        return _line(at, slot, task, 'print_timing', detail)

    rates = ' (    1.00 ms per token,  1000.00 tokens per second)'
    text = (timing(f'prompt eval time = {evaluated:7}.00 ms / {evaluated:5} tokens' + rates)
            + timing('       eval time =      36.00 ms /    37 tokens' + rates)
            + timing(f'      total time = {evaluated + 36:7}.00 ms / {evaluated + 37:5} tokens'))
    if speculative:
        text += timing('draft acceptance = 0.75556 (   34 accepted /    45 generated), mean len = 12.33')
    final = 132 if speculative else 131
    return text + _line(at, slot, task, 'release', f'stop processing: n_tokens = {final}, truncated = 0')


class SlotEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'server.log'

    def snapshot(self, text):
        self.path.write_text(text, encoding='utf-8')
        return summarize(self.path)

    def test_staggered_requests_reuse_slots_not_task_ids(self):
        log = (_line('365.57.000.000', 0, -1, 'select', 'selected slot by id (0)')
               + _start('365.58.000.000', 0, 9)
               + _start('365.59.000.000', 1, 7)
               + _start('366.00.000.000', 2, 8)
               + _end('366.01.000.000', 0, 9, speculative=True)
               + _start('366.01.000.000', 0, 71, 90)
               + _end('366.02.000.000', 1, 7)
               + _end('366.03.000.000', 2, 8)
               + _end('366.04.000.000', 0, 71, 5)
               + _start('366.08.000.000', 1, 120, 94)
               + _end('366.09.000.000', 1, 120, 1))
        result = self.snapshot(log)
        self.assertTrue(result['complete'])
        self.assertNotIn('private-chain', json.dumps(result, allow_nan=False))
        self.assertEqual(result['peak_active'], 3)
        self.assertEqual(result['overlap_s'], 4)
        self.assertEqual(result['active_s'], {'1': 3, '2': 2, '3': 2})
        self.assertEqual(result['totals'], dict(prompt=475, initial=184, evaluated=291,
                                                generated=185, draft=45, accepted=34))
        self.assertEqual([(t['slot'], t['task'], t['initial'], t['evaluated']) for t in result['tasks']],
                         [(0, 9, 0, 95), (1, 7, 0, 95), (2, 8, 0, 95), (0, 71, 90, 5), (1, 120, 94, 1)])
        first = result['tasks'][0]
        self.assertEqual((first['elapsed_s'], first['prompt_ms'], first['eval_ms']), (3, 95, 36))

    def test_equal_stamp_is_not_overlap(self):
        result = self.snapshot(_start('0.01.000.001', 0, 1) + _start('0.01.999.999', 1, 2)
                               + _end('0.01.999.999', 0, 1) + _end('0.02.500.000', 1, 2))
        self.assertTrue(result['complete'])
        self.assertEqual(result['tasks'][0]['elapsed_s'], 0.999998)
        self.assertEqual((result['peak_active'], result['overlap_s']), (1, 0))

    def test_partial_snapshot_does_not_report_a_complete_prefix(self):
        self.assertFalse(summarize(self.path)['complete'])
        self.assertFalse(self.snapshot('')['complete'])
        wave = _start('0.01.000.000', 0, 1) + _end('0.02.000.000', 0, 1)
        start = _start('0.03.000.000', 0, 77)
        end = _end('0.04.000.000', 0, 77)
        self.assertTrue(self.snapshot(wave)['complete'])
        for suffix in (start.splitlines(keepends=True)[0], start, start + end[:-1], start + end[:-20]):
            result = self.snapshot(wave + suffix)
            self.assertFalse(result['complete'])
            self.assertEqual(result['tasks'], [])
        self.assertTrue(self.snapshot(wave + start + end)['complete'])
        truncated = self.snapshot(wave + start + end.replace('truncated = 0', 'truncated = 1'))
        self.assertFalse(truncated['complete'])
        self.assertTrue(truncated['tasks'][1]['truncated'])

    def test_malformed_or_conflicting_records_poison_the_observation(self):
        start = _start('0.01.000.000', 0, 1)
        end = _end('0.02.000.000', 0, 1, speculative=True)
        wave = start + end
        for old, new in (('sampler chain:', 'unknown:'), ('sampler params:', 'sampler params: bogus'),
                         ('task -1', 'task -2'), ('is_child = 0', 'is_child = ?'),
                         ('task.n_tokens = 95', 'task.n_tokens = 94'), ('[91, end)', '[92, end)'),
                         ('prompt eval time', 'prompt eval bad'), ('132 tokens', '133 tokens'),
                         ('0.75556', '0.75500'), ('45 generated', '30 generated'),
                         ('132, truncated', '1337, truncated'), ('truncated = 0', 'truncated = 2'),
                         ('task 1 | stop', 'task 2 | stop'), ('0.02.', '0.60.'), ('0.02.', '0.00.')):
            with self.subTest(old=old, new=new):
                self.assertIn(old, wave)
                self.assertFalse(self.snapshot(wave.replace(old, new))['complete'])
        for line in wave.splitlines(keepends=True)[2:]:
            with self.subTest(record=line):
                if 'draft acceptance' not in line and 'total time' not in line and 'cached n_tokens = 91' not in line:
                    self.assertFalse(self.snapshot(wave.replace(line, ''))['complete'])
                if 'cached n_tokens' not in line:
                    self.assertFalse(self.snapshot(wave.replace(line, line + line))['complete'])
        for bad in (start + _start('0.01.001.000', 0, 2) + end,
                    wave + _start('0.03.000.000', 1, 1) + _end('0.04.000.000', 1, 1),
                    wave + 'corrupted slot launch_slot_: id\n', wave + 'slot release: id 0 | task 1 | ???\n'):
            self.assertFalse(self.snapshot(bad)['complete'])


if __name__ == '__main__':
    unittest.main()

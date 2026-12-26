"""Portable native-stream adaptation and worker evidence edges."""
import unittest

import deep256_agent_qwen as qwen
import deep256_nano_panel as nano
import deep256_panel as deep
from test_deep256_nano_guard import OWNER, clean_worker
from test_deep256_panel import events, frame, stream


class QwenMatch(unittest.TestCase):
    def test_public_stream_cannot_pass_as_private(self):
        with self.assertRaisesRegex(deep.Invalid, 'private Qwen model'):
            qwen._response(stream(events()), deep.MODELS[1])

    def test_split_tool_keeps_identity_counts_and_visible_text(self):
        frames = events()
        frames[-2]['choices'][0]['finish_reason'] = 'tool_calls'
        call = dict(index=0, type='function', id='call-7', function=dict(name='read_file', arguments='{"path":'))
        continuation = dict(index=0, function=dict(arguments='"policy.txt"}'))
        frames[1:3] = [frame(dict(tool_calls=[call])), frame(dict(tool_calls=[continuation]))]
        for event in frames:
            event['model'] = deep.MODELS[1]
        response = qwen._response(stream(frames), deep.MODELS[1])
        row = dict(kind='tool', max_tokens=192)
        nano._grade(row, response, None, None, model=deep.MODELS[1])
        self.assertTrue(row['ok'])
        self.assertEqual(row['usage']['prompt_tokens'], 33)
        self.assertEqual(row['timings']['predicted_n'], 3)
        self.assertEqual(response['choices'][0]['message']['tool_calls'][0]['id'], 'call-7')
        frames[1]['choices'][0]['delta']['content'] = 'also a message'
        with self.assertRaisesRegex(deep.Invalid, 'incorrect tool call'):
            nano._grade(dict(kind='tool', max_tokens=192), qwen._response(stream(frames), deep.MODELS[1]),
                        None, None, model=deep.MODELS[1])

    def test_slot_must_retain_full_context(self):
        slot = dict(id=0, n_ctx=262144)
        qwen._slot([slot], 262144)
        for rows in ([dict(slot, n_ctx=131072)], [slot, dict(slot, id=1)], [dict(slot, id=1)]):
            with self.subTest(rows=rows), self.assertRaisesRegex(deep.Invalid, 'wrong Qwen slot context'):
                qwen._slot(rows, 262144)

    def test_startup_swap_is_not_hidden_by_clean_gpu_samples(self):
        startup = dict(cg=clean_worker(), pids=[])
        startup['cg']['memory.stat']['pswpout'] = 1
        with self.assertRaisesRegex(RuntimeError, 'swap'):
            qwen._workers([{}, startup, dict(cg=clean_worker(), pids=[12])], OWNER, 12)

    def test_monitor_must_cover_the_attested_worker(self):
        idle = dict(cg=clean_worker(), pids=[])
        for samples in ([{}, idle], [dict(cg=clean_worker(), pids=[12]), idle], [dict(cg=clean_worker(), pids=[13])]):
            with self.subTest(samples=samples), self.assertRaises(deep.Invalid):
                qwen._workers(samples, OWNER, 12)

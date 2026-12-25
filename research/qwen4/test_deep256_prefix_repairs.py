"""Portable prefix comparisons: synthetic renderer and native receipts, no host tokenizer."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_panel as p
import deep256_prefix_repairs as prefix


def task(name):
    return SimpleNamespace(name=name, prompt=f'Public brief for {name}.\n```python\n'
                           f'def {name}(): return 0\n```\n\nPrivate request for {name}.')


def render(body):
    text = ''.join(m['role'] + ':' + m['content'] + '\n' for m in body['messages'])
    return p.digest(text), len(text)


def response(body, text, *, cached=0, out=9, finish='stop', offset=0):
    n = render(body)[1] + offset
    return dict(model=p.MODELS[0], content=text, reasoning='', tool_name='', tool_args='', call_id='',
                usage=dict(prompt_tokens=n, completion_tokens=out, total_tokens=n+out),
                timings=dict(cache_n=cached, prompt_n=n-cached, predicted_n=out), finish=finish,
                prompt_tokens=n, completion_tokens=out, cached_tokens=cached, ttft_s=.3,
                visible_ttft_s=.3, wall_s=.8, wall_decode_tps=16.)


class PrefixRepairs(unittest.TestCase):
    def test_only_pin_changes_and_retry_stays_private(self):
        tasks = [task('first'), task('second'), task('third')]

        def run(pin):
            sent, measured = [], []
            replies = iter(['secret submission', 'correct', 'incorrect', 'still incorrect', 'correct'])

            def measure(body):
                measured.append(render(body))
                return measured[-1]

            def chat(body):
                sent.append(body)
                return response(body, next(replies), cached=100 if pin else 0)

            def grade(t, text):
                ok = text == 'correct'
                return dict(ok=ok, reason='' if ok else 'wrong result')

            def clock():
                if not sent:
                    self.assertEqual(len(measured), len(tasks))
                    return 11.
                return 31.

            with patch.object(prefix, 'time', SimpleNamespace(monotonic=clock)):
                arm = prefix.workload(chat, SimpleNamespace(measure=measure), tasks, grade, pin=pin)
            return arm, sent

        a, plain = run(False)
        b, pinned = run(True)
        self.assertEqual(a['signature'], b['signature'])
        self.assertEqual([body.pop('strata_prefix') for body in pinned], [{'messages': 2}] * 5)
        self.assertEqual(plain, pinned)
        rows = b['rows']
        self.assertEqual([[c['role'] for c in r['calls']] for r in rows],
                         [['writer', 'retry'], ['writer', 'retry'], ['writer']])
        summary = b['summary']
        self.assertEqual((summary['first_pass'], summary['retries'], summary['solved']), (1, 2, 2))
        self.assertEqual((summary['seconds'], summary['verified_per_hour']), (20, 360))
        history = plain[0]['messages'][:3]
        self.assertIn('def third()', history[1]['content'])
        self.assertNotIn('Private request', history[1]['content'])
        calls = [c for row in rows for c in row['calls']]
        for body, call in zip(plain, calls, strict=True):
            self.assertTrue(body['cache_prompt'] and body['strata_checkpoint'])
            self.assertNotIn('strata_prefix', body)
            messages = body['messages']
            self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant', 'user'])
            self.assertEqual(messages[:3], history)
            self.assertEqual((call['prompt'], call['n']), render(body))
            self.assertEqual(call['cached'], 100)
        tails = [body['messages'][-1]['content'] for body in plain]
        self.assertEqual(tails[::2], [t.prompt for t in tasks])
        self.assertIn('secret submission', tails[1])
        self.assertIn('wrong result', tails[1])
        self.assertNotIn('secret submission', ''.join(tails[2:]))
        for text in ('secret submission', 'Private request', 'Public brief', 'def third()'):
            self.assertNotIn(text, json.dumps(b))

    def test_signature_covers_full_snapshot_reply_and_verdict(self):
        def run(public='first', reply='one', ok=True):
            tasks = [task(public), task('second')]
            return prefix.workload(lambda body: response(body, reply), SimpleNamespace(measure=render),
                                   tasks, lambda t, text: dict(ok=ok, reason=''), pin=False)
        baseline = run()
        changed = run(public='other')
        self.assertNotEqual(baseline['rows'][1]['calls'][0]['prompt'], changed['rows'][1]['calls'][0]['prompt'])
        self.assertNotEqual(baseline['signature'], run(reply='two')['signature'])
        self.assertNotEqual(baseline['signature'], run(ok=False)['signature'])

    def test_rejects_mismatches_leaks_and_early_length_stop(self):
        def run(**changes):
            def chat(body):
                kw = {k: v for k, v in changes.items() if k in ('offset', 'finish', 'out')}
                row = response(body, 'replacement', **kw)
                row.update(changes)
                return row
            return prefix.workload(chat, SimpleNamespace(measure=render), [task('first')],
                                   lambda t, text: dict(ok=True, reason=''), pin=True)

        for change in (dict(offset=1), dict(cached_tokens=1), dict(finish='length'), dict(out=769),
                       dict(reasoning='trace'), dict(tool_args='{}'), dict(content='<think>hidden</think>')):
            with self.subTest(change=change), self.assertRaises(p.Invalid):
                run(**change)
        capped = run(finish='length', out=768)
        self.assertEqual(capped['rows'][0]['calls'][0]['end'], 'length')

"""CPU only, using the deployed vocabulary and template, never a service."""
import io
import json
import time
import unittest
from copy import deepcopy

import deep256_panel as p


class Response(io.BytesIO):
    status = 200

    def getheader(self, name, default):
        return {'Content-Type': 'text/event-stream; charset=utf-8'}.get(name, default)


def frame(delta, finish=None):
    return dict(model=p.MODELS[0], id='completion', choices=[dict(index=0, delta=delta, finish_reason=finish)])


def stream(frames, *, done=True):
    data = b': ping\n\n' + b''.join(b'data: '+json.dumps(e).encode()+b'\n\n' for e in frames)
    return p.sse(Response(data+(b'data: [DONE]\n\n' if done else b'')), time.monotonic()-.2)


def events():
    end = frame({}, 'stop')
    end['timings'] = dict(cache_n=0, prompt_n=33, predicted_n=3)
    usage = dict(prompt_tokens=33, completion_tokens=3, total_tokens=36,
                 prompt_tokens_details={'cached_tokens': 0})
    return [frame({'role': 'assistant'}), frame({'reasoning_content': 'think'}), frame({'content': 'answer'}),
            end, dict(model=p.MODELS[0], id='completion', choices=[], usage=usage)]


class Streams(unittest.TestCase):
    def test_native(self):
        row = stream(events())
        self.assertEqual(row['content'], 'answer')
        self.assertLess(row['ttft_s'], row['visible_ttft_s'])
        self.assertAlmostEqual(row['wall_decode_tps']*row['decode_s'], 2)
        self.assertAlmostEqual(row['wall_prefill_tps']*row['ttft_s'], 33)

    def test_no_invented_work(self):
        for field in ('cache_n', 'prompt_n', 'predicted_n'):
            ev = events()
            del ev[-2]['timings'][field]
            with self.assertRaises(p.Invalid):
                stream(ev)
        ev = events()
        ev[-2]['timings'].update(cache_n=8, prompt_n=25)
        with self.assertRaises(p.Invalid):
            stream(ev)
        ev[-1]['usage']['prompt_tokens_details']['cached_tokens'] = 8
        self.assertIsNone(stream(ev)['wall_prefill_tps'])
        ev[-2]['timings']['prompt_n'] += 1
        with self.assertRaises(p.Invalid):
            stream(ev)

    def test_malformed_stream(self):
        with self.assertRaises(p.Invalid):
            stream(events(), done=False)
        with self.assertRaises(p.Invalid):
            p.sse(Response(b'data: {"id":"a","id":"b"}\n\n'), time.monotonic())
        for item in ({'model': 'wrong'}, {'choices': []}, {'error': {}}, {'choices': events()[0]['choices']*2},
                     {'choices': [{'index': 1, 'delta': {}}]}):
            ev = events()
            ev[1].update(item)
            with self.assertRaises(p.Invalid):
                stream(ev)
        ev = events()
        ev[2] = frame({'content': 'repeating ' * 60})
        with self.assertRaises(p.Invalid):
            stream(ev)

    def test_comment_rules_are_not_generation_loops(self):
        for prefix, mark, width in (('# ', '=', 60), ('    // ', '-', 80), ('-- ', '*', 120)):
            with self.subTest(prefix=prefix, width=width):
                rule = prefix + mark * width
                text = f'{rule}\r\n{prefix}Storage plugins\r\n{rule}\r\nclass Store: pass'
                ev = events()
                ev[2:3] = [frame({'content': text[:31]}), frame({'content': text[31:]})]
                self.assertEqual(stream(ev)['content'], text)

    def test_aligned_continuation_across_events_is_preserved(self):
        for width in (48, 56, 120):
            text = 'def f():\n    return dict(first=1,\n' + ' '*width + 'second=2)\n'
            ev = events()
            ev[2:3] = [frame({'content': text[:50]}), frame({'content': text[50:]})]
            self.assertEqual(stream(ev)['content'], text)

    def test_formatting_does_not_hide_loops(self):
        rule = '# ' + '=' * 60 + '\n'
        for loop in (rule * 6, '# ' + '=' * 512, 'x' * 64, '=' * 60, '# ' + 'word ' * 60,
                     ' ' * 121 + 'x', ' ' * 56 + '\n', 'x' + ' ' * 56 + 'y', (' ' * 56 + 'send()\n') * 6,
                     'repeat!!' * 6, ('send()\n' + rule) * 6):
            with self.subTest(loop=loop[:20]):
                ev = events()
                ev[2] = frame({'content': rule + 'def send(): pass\n' + loop})
                with self.assertRaisesRegex(p.Invalid, 'repetitive output'):
                    stream(ev)

    def test_tool_history(self):
        ev = events()
        ev[-2]['choices'][0]['finish_reason'] = 'tool_calls'
        call = dict(index=0, type='function', id='true-ID', function={'name': 'read_file', 'arguments': '{"path":'})
        ev[1:3] = [frame({'tool_calls': [call]}), frame({'tool_calls': [dict(index=0, function={'arguments': '"policy.txt"}'})]})]
        row = stream(ev)
        self.assertTrue(p._grant(row, 'policy.txt'))
        pair = p._tool_pair(row, 'result')
        p._check_ids(pair, ['true-ID'])
        with self.assertRaises(p.Invalid):
            p._check_ids(pair, ['fake'])
        pair[1]['tool_call_id'] = 'fake'
        with self.assertRaises(p.Invalid):
            p._check_ids(pair, ['true-ID'])
        with self.assertRaises(p.Invalid):
            stream([ev[1], *ev])
        call['id'] = ''
        with self.assertRaises(p.Invalid):
            stream(ev)


class Workloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = p.fixtures()

    def test_real_render_and_growth(self):
        history, turns = p._growth_history(), []
        previous = ''
        for i, size in enumerate(p.GROWTH):
            user, expected = p._turn(self.f, i, history)
            history.append(user)
            request = p._body(history, 192, tools=True)
            rendered = self.f.render(request)
            self.assertTrue(rendered.startswith(previous))
            previous = rendered
            count = self.f.measure(request)[1]
            self.assertLessEqual(abs(count-size), 128)
            turns.append(dict(target=size, content=json.dumps(expected)))
            history.append(p.message('assistant', turns[-1]['content']))
        p._verify_growth(turns)
        with self.assertRaises(p.Invalid):
            p._verify_growth(turns[:-1])
        turns[1]['content'] = turns[0]['content']
        with self.assertRaises(p.Invalid):
            p._verify_growth(turns)

    def test_scoped_pin_stops_before_optout_and_private_branches(self):
        import deep256_prefix_tail as tail
        sent = []

        def measured(body):
            cached = 16500 if 1 <= len(sent) <= 6 else 0
            sent.append(tail.reserve_tail(body))
            n = self.f.measure(body)[1]
            ev = events()
            ev[1:3] = [frame({'content': 'wrong key'})]
            ev[-2]['timings'].update(cache_n=cached, prompt_n=n-cached)
            ev[-1]['usage'].update(prompt_tokens=n, total_tokens=n+3,
                                   prompt_tokens_details={'cached_tokens': cached})
            return stream(ev)

        result = tail.scoped_screen(measured, self.f)
        self.assertEqual(len(result['samples']), 12)
        for body in sent[:7]:
            self.assertEqual(body['strata_prefix'],
                             dict(message=0, chars=len(body['messages'][0]['content'])-512))
        for body in sent[7:]:
            self.assertNotIn('strata_prefix', body)
        self.assertFalse(any(row['correct'] for row in result['samples']))

    def test_prefix_isolates_private_tails_and_invalidates_changed_snapshot(self):
        import deep256_prefix as prefix
        a, b, resume, changed = prefix.branches(self.f)
        rendered = [self.f.render(body) for _, body, _ in (a, b, resume, changed)]
        for (_, body, _), prompt in zip((a, b, resume, changed), rendered):
            self.assertEqual(self.f.render(dict(body, strata_prefix={'messages': 1})), prompt)
        self.assertIn(a[2], rendered[0])
        self.assertIn(b[2], rendered[1])
        self.assertNotIn(a[2], rendered[1])
        self.assertIn(a[2], rendered[2])
        self.assertNotIn(b[2], rendered[2])
        self.assertNotIn(changed[2], rendered[0])
        self.assertIn(changed[2], rendered[3])
        self.assertNotIn(p._salt('repository'), rendered[3])

    def test_needle_and_oracles(self):
        body, answer = self.f.needle(32768, 'cold')
        self.assertLessEqual(abs(self.f.measure(body)[1]-32768), 128)
        self.assertFalse(p._answer(' '.join(answer.split()[:2]), answer))
        self.assertFalse(p._answer('here '+answer, answer))
        task = self.f.holdouts['price']
        source = 'def price(count):\n    return min(295, max(0,min(count,9))*13+max(count-9,0)*6)'
        text = f'```python\n{source}\n```\n```json\n{json.dumps(p._expected(task))}\n```'
        self.assertTrue(p.grade_holdout(text, task)[0])
        self.assertFalse(p.grade_holdout(text.replace('-9', '-11'), task)[0])
        self.assertFalse(p.grade_holdout(text.replace('[-7], 0', '[-7], false'), task)[0])

    def test_native_miss_and_reused_cold(self):
        def measured(body):
            n = self.f.measure(body)[1]
            ev = events()
            ev[1:3] = [frame({'content': 'wrong key'})]
            ev[-2]['timings'].update(cache_n=cached, prompt_n=n-cached)
            ev[-1]['usage'].update(prompt_tokens=n, total_tokens=n+3,
                                   prompt_tokens_details={'cached_tokens': cached})
            return stream(ev)

        cached = 0
        panel = p._Panel(measured, self.f)
        panel.needle(32768)
        self.assertFalse(panel.samples[0]['correct'])
        cached = 16
        with self.assertRaises(p.Invalid):
            panel.needle(32768, 1)

    def test_code_with_trailing_design_notes_is_not_source(self):
        src = 'class Cache:\n    def get(self, k): return self.data.get(k)\n    def put(self, k, v): self.data[k] = v'
        row = dict(content=src, completion_tokens=190)
        self.assertTrue(p._sustained(row, 'code'))
        row['content'] = f'```python\n{src}\n```\n\n**Key design points:**\n- Lazy expiration'
        self.assertFalse(p._sustained(row, 'code'))

    def test_screen_includes_native_tool_and_32k_gate(self):
        # Recorded-format protocol data with known integer implementations. A single wrong key at
        # 32K must fail the panel even when the code score and paired decode samples are complete.
        lru = ('class LRU:\n    def get(self, k):\n        return self.entries.get(k)\n'
               '    def put(self, k, v):\n        self.entries[k] = v')
        programs = [
            'def overlap(a,b,c,d): return max(0,min(max(a,b),max(c,d))-max(min(a,b),min(c,d))+1)',
            'def shipping(grams,express): return 0 if grams<=0 else 240+35*max(0,(grams-251)//250)+120*express',
            'def remaining(capacity,used,reserve): return max(0,max(0,capacity)-max(0,used)-max(0,reserve))',
            'def fare(minutes,weekend): return min(425,max(0,(minutes+4)//20)*(60 if weekend else 85))',
            'def price(count): return min(243,11*max(0,min(8,count))+7*max(0,count-8))',
        ]
        prose = 'Page splits coordinate secondary readers. ' + ' '.join(f'leaf{i}' for i in range(110))
        _, correct = self.f.needle(4096, 'cold-4096-0')
        answers = iter([lru, *programs[:4], None, programs[4], *([lru, prose]*6), correct, 'wrong',
                        *([p._salt('cached-value')]*8)])

        def chat(body):
            text = next(answers)
            n = self.f.measure(body)[1]
            ev = events()
            cached = 16384 if body['cache_prompt'] and body['messages'][-1]['content'][:12] != p._salt('prefix-seed') else 0
            if text is None:
                ev[-2]['choices'][0]['finish_reason'] = 'tool_calls'
                delta = {'tool_calls': [dict(id='live-tool', type='function', index=0,
                                             function=dict(name='read_file', arguments='{"path":"policy.txt"}'))]}
            else:
                delta = dict(content=text)
            if text == programs[4]:
                self.assertEqual(body['messages'][-1]['tool_call_id'], 'live-tool')
            out = 190 if text in (lru, prose) else 38
            ev[1:3] = [frame(delta)]
            ev[-2]['timings'].update(cache_n=cached, prompt_n=n-cached, predicted_n=out)
            ev[-1]['usage'].update(prompt_tokens=n, completion_tokens=out, total_tokens=n+out,
                                   prompt_tokens_details={'cached_tokens': cached})
            return stream(ev)

        row = p.run_panel(chat, self.f, full=False)
        self.assertFalse(row['valid'])
        self.assertEqual(row['summary']['passed_cases'], 164)
        self.assertEqual(row['summary']['failures'], ['cold-32768-0'])
        self.assertEqual(len(row['metrics']['cached_ttft_s']), 6)
        self.assertNotIn('live-tool', json.dumps(row))

    def test_growth_pairs_equivalent_json_without_correcting_bad_values(self):
        facts = p._facts()[1]
        compact = json.dumps(dict(reversed(facts.items())), separators=(',', ':'))
        pretty = json.dumps(facts, indent=2)
        replies = [p._archive_reply(text, facts) for text in (compact, pretty)]
        self.assertEqual(json.loads(replies[0]), facts)
        self.assertEqual(replies[0], replies[1])
        for value in (str(facts['retry_increment']), 0, False):
            wrong = json.dumps(dict(facts, retry_increment=value))
            self.assertIsNone(p._archive_reply(wrong, facts))

    def test_growth_rejects_explained_or_fenced_correct_facts(self):
        facts = p._facts()[0]
        text = json.dumps(facts)
        for reply in ('Analysis:\n'+text, '```json\n'+text+'\n```', text[:-1]):
            self.assertFalse(p._answer(reply,facts))

    def test_truncated_growth_cannot_pass_or_extend_history(self):
        def chat(body):
            self.assertEqual([m['role'] for m in body['messages']],['system','user'])
            n = self.f.measure(body)[1]
            out = body['max_tokens']
            ev = events()
            ev[1:3] = [frame({'content':json.dumps(p._facts()[0])})]
            ev[-2]['choices'][0]['finish_reason'] = 'length'
            ev[-2]['timings'].update(cache_n=0,prompt_n=n,predicted_n=out)
            ev[-1]['usage'].update(prompt_tokens=n,completion_tokens=out,total_tokens=n+out,
                                   prompt_tokens_details={'cached_tokens':0})
            return stream(ev)

        panel = p._Panel(chat,self.f)
        with self.assertRaises(p._RejectedAnswer):
            panel.grow()
        self.assertEqual([(s['name'],s['correct'],s['finish']) for s in panel.samples],
                         [('grow-40000',False,'length')])

    def test_real_long_prompts(self):
        body, answer = self.f.needle(260096, 'max')
        text = self.f.render(body)
        for frac, value in zip((.05, .5, .95), answer.split()):
            n = len(self.f.tok.encode(text.split(value)[0], parse_special=True))
            self.assertLessEqual(abs(n-frac*260096), 128)
        self.assertLessEqual(abs(self.f.measure(body)[1]-260096), 128)
        row = dict(tool_name='read_file', tool_args='{"path":"retry.txt"}', call_id='fresh')
        history = [p._user('read retry.txt'), *p._tool_pair(row, 'try again')]
        count = self.f.measure(p._body(history, 100, tools=True))[1]
        self.assertGreater(count, self.f.measure(p._body([history[0]], 100, tools=True))[1])
        for task in self.f.holdouts.values():
            self.assertLess(len(self.f.tok.encode(json.dumps(p._expected(task)))), self.f.budgets[task[0]])


class Decisions(unittest.TestCase):
    def setUp(self):
        metrics = dict(code_decode_tps=[200]*6, prose_decode_tps=[190]*6, cached_ttft_s=[.15]*6,
                       cold_128k_ttft_s=[40]*6, continuation_240k_wall_s=[4]*6,
                       cold_4k_ttft_s=[1.2], cold_32k_ttft_s=[10])
        self.a = dict(safety_ok=True, valid=True, full=True, startup_s=35, gpu_free_min_mib=1536,
                      summary=dict(passed_cases=164, median_verified_wall_s=4), fixtures_sha256='sha256',
                      samples=[dict(name='needle', cache='cold', budget=128, prompt_sha256='same')],
                      fingerprints={'needle': 'same'}, metrics=metrics,
                      holdouts={name: dict(solved=True, wall_s=4) for name in p._holdouts()})
        self.b = deepcopy(self.a)
        self.b['metrics']['code_decode_tps'] = [215]*6

    def compare(self, *, lossless=False):
        return p.decide(self.a, self.b, self.a, primary='code_decode_tps', lossless=lossless)

    def test_loss_and_quality_win(self):
        self.b['holdouts']['backoff']['solved'] = False
        self.assertEqual(self.compare()['paired_losses'], ['backoff'])
        self.assertFalse(self.compare()['passed'])
        self.a['holdouts']['overlap']['solved'] = False
        self.assertFalse(self.compare()['passed'])
        self.b['holdouts']['backoff']['solved'] = True
        self.b['metrics']['code_decode_tps'] = [199]*6
        self.assertTrue(self.compare()['passed'])
        self.b['metrics']['cold_128k_ttft_s'] = [45]*6
        self.assertFalse(self.compare()['passed'])

    def test_noisy_and_unpaired(self):
        right = deepcopy(self.a)
        right['metrics']['code_decode_tps'] = [210]*6
        self.assertFalse(p.decide(self.a, self.b, right, primary='code_decode_tps', lossless=False)['passed'])
        self.b['metrics']['code_decode_tps'] = [202]*6
        self.assertFalse(self.compare()['passed'])
        self.b['metrics']['code_decode_tps'] = [180, 185, 218, 223, 240, 260]
        self.assertFalse(self.compare()['passed'])
        self.b['metrics']['code_decode_tps'] = [215]*5
        self.assertFalse(self.compare()['valid'])

    def test_receipt_identity_and_parity(self):
        self.assertTrue(self.compare(lossless=True)['passed'])
        self.b['fingerprints']['needle'] = 'another'
        self.assertFalse(self.compare(lossless=True)['passed'])
        self.b['metrics']['code_decode_tps'] = [230]*6
        self.assertTrue(self.compare()['repeat_required'])
        self.b['samples'][0]['cache'] = 'warm'
        self.assertFalse(self.compare()['valid'])

    def test_invalid_controls(self):
        self.a['gpu_free_min_mib'] = 1535
        self.assertFalse(self.compare()['valid'])
        self.a['gpu_free_min_mib'] = 1536
        del self.a['safety_ok']
        self.assertFalse(self.compare()['valid'])

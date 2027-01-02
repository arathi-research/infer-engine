"""Offline llama.cpp wire fixtures for the private Glimmer context probe."""

import hashlib
import json
import re
from threading import Barrier
import unittest

from context_probe import run_context, run_lanes


class Server:
    def __init__(self):
        self.vocab = {}
        self.pieces = ['']  # BOS
        self.turns = []
        self.answers = []
        self.edits = [{}, {}]
        self.extra = ''
        self.ignore_effort = None
        self.dates = ['2027-01-01', '2027-01-01']
        self.ignore_date = False
        self.next_system = ''

    def tokenize(self, text):
        for piece in re.findall(r'<\|\w+\|>|[A-Za-z]+|[0-9]{1,3}|.', text, re.S):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.pieces)
                self.pieces.append(piece)
            yield self.vocab[piece]

    def __call__(self, path, body):
        if path == '/tokenize':
            bos = [0] if body['add_special'] else []
            return dict(tokens=bos + list(self.tokenize(body['content'])))
        if path == '/apply-template':
            effort = body.get('reasoning_effort', 'xhigh')
            if self.ignore_effort == len(self.turns):
                effort = 'xhigh'
            strength = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}[effort]
            date = self.dates[len(self.turns)]
            if not self.ignore_date:
                date = body.get('chat_template_kwargs', {}).get('current_date', date)
            turns = []
            for msg in body['messages']:
                role, text = msg['role'], msg['content']
                if role == 'system':
                    text += f'\n\nCurrent date: {date}.\n\nReasoning strength: {strength}.'
                    if self.turns:
                        text += self.next_system
                if role == 'assistant':
                    role += ' to=user'
                    turns.append(f'<|start|>{role}<|message|>{text}<|eom|>')
                else:
                    turns.append(f'<|start|>{role}<|message|>{text}<|eot|>')
            if self.turns:
                turns.append(self.extra)
            return dict(prompt=''.join(turns) + '<|start|>assistant')
        if path != '/completion':
            raise AssertionError('unexpected endpoint')
        ids = body['prompt']
        text = ''.join(self.pieces[i] for i in ids)
        facts = dict(re.findall(r'config/releases.toml: (\w+) = (\d{8})', text))
        keys = re.findall(r'Release IDs for (.*?)\?', text)[-1].split(', ')
        answer = ' '.join(facts[key] for key in keys)
        cached = len(self.turns[0]['ids']) if body['cache_prompt'] else 0
        n = len(list(self.tokenize(answer))) + 1
        reply = dict(content=answer, id_slot=body['id_slot'], stop=True, stop_type='eos', truncated=False,
                     tokens_evaluated=len(ids), tokens_predicted=n, tokens_cached=len(ids) + n - 1,
                     timings=dict(cache_n=cached, prompt_n=len(ids) - cached,
                                  predicted_n=n, prompt_ms=12.5))
        reply.update(self.edits[len(self.turns)])
        self.turns.append(dict(text=text, ids=ids, keys=keys, facts=facts, cap=body['n_predict'],
                               seed=body['seed'], cache=body['cache_prompt']))
        self.answers.append(reply['content'])
        return {key: reply[key] for key in body['response_fields']}


class Slots:
    """One tokenizer and separate histories. A serial client cannot satisfy either wave."""

    def __init__(self, slots):
        self.lanes = [Server() for _ in range(slots)]
        for lane in self.lanes[1:]:
            lane.pieces = self.lanes[0].pieces
            lane.vocab = self.lanes[0].vocab
        self.waves = [Barrier(slots), Barrier(slots)]

    def __call__(self, path, body):
        if path != '/completion':
            return self.lanes[0](path, body)
        lane = self.lanes[body['id_slot']]
        self.waves[len(lane.turns)].wait(timeout=3)
        return lane(path, body)


class ContextProbeTest(unittest.TestCase):
    def test_real_depths_distinct_questions_reuse_and_redaction(self):
        for window in (4096, 32768, 131072, 262144):
            with self.subTest(window=window):
                server = Server()
                result = run_context(server, window=window)
                self.assertTrue(result['solved'])
                a, b = server.turns
                self.assertTrue(set(a['keys']).isdisjoint(b['keys']))
                self.assertTrue(b['text'].startswith(a['text'] + server.answers[0] +
                                                     '<|eot|><|start|>user<|message|>'))
                self.assertEqual(b['text'].count('Reasoning strength: 8.'), 1)
                self.assertLessEqual(abs(len(a['ids']) / window - .95), .01)
                self.assertEqual(result['retrieval']['reused_tokens'], 0)
                self.assertEqual(result['follow_up']['reused_tokens'], len(a['ids']))
                report = json.dumps(result, allow_nan=False)
                self.assertNotIn('config/releases.toml', report)
                for name, turn, answer in zip(('retrieval', 'follow_up'), server.turns, server.answers):
                    row = result[name]
                    self.assertLessEqual(row['prompt_tokens'] + turn['cap'], window)
                    self.assertEqual(row['answer_sha256'], hashlib.sha256(answer.encode()).hexdigest())
                    self.assertNotIn(answer, report)
                    self.assertEqual(row['server_ttft_ms'], 12.5)
                    for pos, key in zip(row['fact_start_tokens'], turn['keys'], strict=True):
                        marker = list(server.tokenize(f" {key} = {turn['facts'][key]}"))
                        self.assertEqual(turn['ids'][pos:pos + len(marker)], marker)

    def test_two_independent_waves_at_each_width(self):
        for slots, window in ((2, 262144), (4, 4096)):
            with self.subTest(slots=slots):
                server = Slots(slots)
                server.lanes[0].dates[1] = '2027-01-02'
                result = run_lanes(server, slots=slots, window=window)
                self.assertTrue(result['solved'])
                self.assertEqual([row['id_slot'] for row in result['lanes']], list(range(slots)))
                self.assertEqual(len(result['wave_wall_s']), 2)
                for wall, overlap in zip(result['wave_wall_s'], result['wave_client_overlap'], strict=True):
                    self.assertGreater(overlap['all_clients_s'], 0)
                    self.assertLessEqual(overlap['all_clients_s'], wall)
                report = json.dumps(result, allow_nan=False)
                keys, values = set(), set()
                for lane, row in zip(server.lanes, result['lanes'], strict=True):
                    first, follow = lane.turns
                    self.assertFalse(first['cache'])
                    self.assertTrue(follow['cache'])
                    self.assertEqual(row['seed'], 173 + row['id_slot'])
                    self.assertEqual(first['seed'], row['seed'])
                    self.assertEqual(follow['seed'], row['seed'])
                    self.assertLessEqual(abs(len(first['ids']) / window - .95), .01)
                    self.assertLessEqual(len(follow['ids']) + follow['cap'], window)
                    self.assertTrue(follow['text'].startswith(first['text'] + lane.answers[0] + '<|eot|>'))
                    self.assertEqual(row['follow_up']['reused_tokens'], len(first['ids']))
                    self.assertTrue(row['reuse_ok'])
                    self.assertTrue(keys.isdisjoint(first['facts']))
                    self.assertTrue(values.isdisjoint(first['facts'].values()))
                    keys.update(first['facts'])
                    values.update(first['facts'].values())
                    self.assertCountEqual(first['keys'] + follow['keys'], first['facts'].keys())
                    for answer in lane.answers:
                        self.assertNotIn(answer, report)
                self.assertEqual(len(values), 6 * slots)

    def test_misrouted_or_boolean_slot_rejected_on_either_wave(self):
        for turn, wrong in ((0, 0), (1, True)):
            with self.subTest(turn=turn):
                server = Slots(2)
                server.lanes[1].edits[turn]['id_slot'] = wrong
                with self.assertRaisesRegex(ValueError, 'slot'):
                    run_lanes(server, slots=2, window=4096)
                self.assertEqual([len(s.turns) for s in server.lanes], [turn + 1] * 2)

    def test_wrong_or_leaked_reply_disqualifies_only_its_lane(self):
        control = Slots(2)
        run_lanes(control, slots=2, window=4096)
        first, follow = control.lanes[1].answers
        for turn, text, grades in (
            (1, control.lanes[0].answers[1], ('solved', 'wrong_answer')),
            (0, 'incorrect', ('wrong_answer', 'solved')),
            (0, first + ' ' + follow, ('wrong_answer', 'leaked_by_first_turn')),
        ):
            with self.subTest(grades=grades):
                server = Slots(2)
                server.lanes[1].edits[turn]['content'] = text
                result = run_lanes(server, slots=2, window=4096)
                self.assertFalse(result['solved'])
                good, bad = result['lanes']
                self.assertTrue(good['solved'])
                self.assertFalse(bad['solved'])
                self.assertEqual((bad['retrieval']['grade'], bad['follow_up']['grade']), grades)
                if turn == 0:
                    self.assertIn(text + '<|eot|>', server.lanes[1].turns[1]['text'])

    def test_reuse_loss_is_not_a_retrieval_grade_or_false_cache_credit(self):
        for loss in (1, 500, -100):
            with self.subTest(loss=loss):
                server = Slots(2)

                def post(path, body):
                    result = server(path, body)
                    if path == '/completion' and body['cache_prompt'] and body['id_slot'] == 1:
                        result['timings']['cache_n'] -= loss
                        result['timings']['prompt_n'] += loss
                    return result

                if loss < 0:
                    with self.assertRaisesRegex(ValueError, 'counts'):
                        run_lanes(post, slots=2, window=4096)
                    continue
                result = run_lanes(post, slots=2, window=4096)
                self.assertEqual(result['solved'], loss == 1)
                self.assertTrue(result['lanes'][0]['solved'])
                row = result['lanes'][1]
                self.assertEqual(row['reuse_ok'], loss == 1)
                self.assertEqual(row['retrieval']['grade'], 'solved')
                self.assertEqual(row['follow_up']['grade'], 'solved')

    def test_one_changed_prefix_prevents_the_entire_follow_up_wave(self):
        server = Slots(2)

        def post(path, body):
            result = server(path, body)
            if path == '/tokenize' and body['add_special'] and server.lanes[1].turns:
                if body['content'].startswith(server.lanes[1].turns[0]['text']):
                    result['tokens'][1] += 1
            return result

        with self.assertRaisesRegex(ValueError, 'prefix'):
            run_lanes(post, slots=2, window=4096)
        self.assertEqual([len(s.turns) for s in server.lanes], [1, 1])

    def test_single_slot_and_invalid_widths(self):
        result = run_lanes(Server(), slots=1, window=4096)
        self.assertTrue(result['solved'])
        self.assertEqual(result['lanes'][0]['id_slot'], 0)
        for slots in (True, 0, 3, 4.0):
            with self.assertRaisesRegex(ValueError, 'slots'):
                run_lanes(Server(), slots=slots, window=4096)

    def test_midnight_does_not_change_the_transcript_or_rerun(self):
        baseline = run_context(Server(), window=4096)
        for days in (['2027-01-01', '2027-01-02'], ['2027-01-02', '2027-01-02']):
            with self.subTest(days=days):
                server = Server()
                server.dates = days
                result = run_context(server, window=4096)
                self.assertTrue(result['solved'])
                for turn in ('retrieval', 'follow_up'):
                    self.assertEqual(result[turn]['prompt_sha256'], baseline[turn]['prompt_sha256'])
                self.assertEqual(result['follow_up']['reused_tokens'], len(server.turns[0]['ids']))

    def test_ignored_date_and_unrelated_header_changes_are_not_accepted(self):
        server = Server()
        server.dates = ['2027-01-02', '2027-01-02']
        server.ignore_date = True
        with self.assertRaisesRegex(ValueError, 'snapshot date'):
            run_context(server, window=4096)
        self.assertFalse(server.turns)

        server = Server()
        server.next_system = ' Different instructions.'
        with self.assertRaisesRegex(ValueError, 'changed the system prompt'):
            run_context(server, window=4096)
        self.assertEqual(len(server.turns), 1)

    def test_rejects_silent_xhigh_default_before_either_completion(self):
        for turn in (0, 1):
            server = Server()
            server.ignore_effort = turn
            with self.assertRaisesRegex(ValueError, 'low reasoning effort'):
                run_context(server, window=4096)
            self.assertEqual(len(server.turns), turn)

    def test_missing_budget_never_sends_second_completion(self):
        server = Server()
        server.extra = '! ' * 128
        with self.assertRaisesRegex(ValueError, 'budget'):
            run_context(server, window=4096)
        self.assertEqual(len(server.turns), 1)

    def test_invalid_window(self):
        for size in (4095, 262145, 4096.0):
            with self.assertRaises(ValueError):
                run_context(Server(), window=size)

    def test_correct_text_cannot_mask_truncation_or_length_stop(self):
        for index, field, value in ((0, 'truncated', True), (1, 'truncated', True),
                                    (1, 'stop_type', 'limit')):
            with self.subTest(index=index, field=field):
                server = Server()
                server.edits[index][field] = value
                self.assertFalse(run_context(server, window=4096)['solved'])

    def test_rejects_silent_prompt_loss_and_false_reuse(self):
        for index, edit in ((0, {'tokens_evaluated': 2048}),
                            (1, {'timings': dict(cache_n=4096, prompt_n=1, predicted_n=12)})):
            server = Server()
            server.edits[index] = edit
            with self.assertRaisesRegex(ValueError, 'counts'):
                run_context(server, window=4096)

    def test_wrong_first_answer_is_preserved_not_corrected(self):
        server = Server()
        server.edits[0]['content'] = 'incorrect'
        result = run_context(server, window=4096)
        self.assertFalse(result['solved'])
        self.assertEqual(result['follow_up']['grade'], 'solved')
        self.assertIn('incorrect<|eot|>', server.turns[1]['text'])

    def test_no_credit_for_echo_extra_text_or_leaked_follow_up(self):
        control = Server()
        run_context(control, window=4096)
        first, follow = control.answers
        for index, text in ((1, first), (1, follow + ' or ' + first), (0, first + ' ' + follow)):
            server = Server()
            server.edits[index]['content'] = text
            result = run_context(server, window=4096)
            self.assertFalse(result['solved'])
            self.assertNotEqual(result['follow_up']['grade'], 'solved')


if __name__ == '__main__':
    unittest.main()

"""Offline mixed-worker wire fixtures; no generation endpoints."""

import re
import unittest

from mixed_context import prepare
from test_context_probe import Server


class Templates(Server):
    def __init__(self, lane):
        super().__init__()
        self.lane = lane
        self.change = lambda text: text
        self.prompt = ''

    def __call__(self, path, body):
        if path == '/tokenize':
            return super().__call__(path, body)
        if path != '/apply-template':
            raise AssertionError('unexpected endpoint')
        if self.lane == 0:
            prompt = super().__call__(path, body)['prompt']
        else:
            options = body['chat_template_kwargs']
            effort = options['reasoning_effort'] if options['enable_thinking'] else 'off'
            prompt = f'<|im_start|>system\nReasoning effort is set to {effort}.\n'
            for i, message in enumerate(body['messages']):
                if i:
                    prompt += f"<|im_start|>{message['role']}\n"
                if message['role'] == 'assistant':
                    prompt += '<think>' + message.get('reasoning_content', '') + '</think>'
                prompt += message['content'] + '<|im_end|>\n'
            prompt += '<|im_start|>assistant\n<think>'
        self.prompt = self.change(prompt)
        return dict(prompt=self.prompt)


class MixedContextTest(unittest.TestCase):
    def test_exact_chat_size_independent_deep_facts_and_real_history(self):
        for target in (4096, 249000):
            used = set()
            for lane, model in enumerate(('glimmer-qwen4-2x256k', 'qwen4-companion-256k')):
                with self.subTest(target=target, lane=lane):
                    server = Templates(lane)
                    case = prepare(server, model, lane, target)
                    prompt = server.prompt
                    self.assertEqual(case.tokens, target)
                    self.assertEqual(1 + sum(1 for _ in server.tokenize(prompt)), target)
                    facts = dict(re.findall(r'config/releases.toml: (\w+) = (\d{8})', prompt))
                    self.assertEqual(len(facts), 6)
                    self.assertTrue(used.isdisjoint(facts.values()))
                    used.update(facts.values())
                    self.assertTrue(set(case.expected).isdisjoint(case.next_expected))
                    self.assertNotIn('config/releases.toml', repr(case))
                    actual = dict(role='assistant', content='wrong', reasoning_content='check the release file')
                    follow = case.follow(actual)
                    self.assertEqual(follow['messages'][:2], case.request['messages'])
                    self.assertEqual(follow['messages'][2], actual)
                    self.assertEqual(len(case.request['messages']), 2)
                    self.assertNotRegex(follow['messages'][-1]['content'], r'\d')
                    for body, expected in ((case.request, case.expected), (follow, case.next_expected)):
                        self.assertEqual(body['model'], model)
                        self.assertEqual(body['reasoning_effort'], 'high')
                        self.assertEqual((body['temperature'], body['max_tokens']), (0, 2048))
                        self.assertTrue(body['cache_prompt'])
                        self.assertFalse(body['stream'])
                        keys = re.search(r'Release IDs for (.*?)\?', body['messages'][-1]['content'])[1]
                        self.assertEqual(tuple(facts[key] for key in keys.split(', ')), expected)

    def test_silent_effort_change_and_answer_prefill_on_either_turn(self):
        for lane, old, new in ((0, '256.', '512.'), (1, 'high.', 'off.'),
                               (0, 'assistant', 'assistant to=user<|message|>'),
                               (1, '<think>', '<think></think>')):
            for follow in (False, True):
                server = Templates(lane)
                if follow:
                    case = prepare(server, 'model', lane, 4096)
                server.change = lambda text: text.replace(old, new)
                with self.assertRaisesRegex(ValueError, 'effort|generation'):
                    if follow:
                        case.follow(dict(role='assistant', content='reply'))
                    else:
                        prepare(server, 'model', lane, 4096)

    def test_reject_leaks_missing_reply_and_context_overflow(self):
        server = Templates(1)
        case = prepare(server, 'model', 1, 4096)
        for field in ('content', 'reasoning_content'):
            message = dict(role='assistant', content='reply')
            message[field] = case.next_expected[0]
            with self.assertRaisesRegex(ValueError, 'leaked'):
                case.follow(message)
        server.change = lambda text: text.replace('reply', '')
        with self.assertRaisesRegex(ValueError, 'history'):
            case.follow(dict(role='assistant', content='reply'))
        server.change = lambda text: text.replace('reply', 'reply' + 'a1' * 131072)
        with self.assertRaisesRegex(ValueError, 'budget'):
            case.follow(dict(role='assistant', content='reply'))

    def test_reject_invalid_bounds_and_misplaced_token_spans(self):
        for lane, target in ((True, 4096), (2, 4096), (0, 4095), (1, 4096.0), (0, 260096)):
            with self.assertRaises(ValueError):
                prepare(None, 'model', lane, target)
        server = Templates(0)

        def shifted(path, body):
            result = server(path, body)
            if path == '/tokenize' and body['add_special']:
                ids = result['tokens']
                result['tokens'] = ids[1000:] + ids[:1000]
            return result

        with self.assertRaisesRegex(ValueError, 'misplaced'):
            prepare(shifted, 'model', 0, 4096)


if __name__ == '__main__':
    unittest.main()

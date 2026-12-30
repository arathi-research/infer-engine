import os
import unittest

import native_chat as nc


class ValidationTests(unittest.TestCase):
    def test_reject_duplicate_and_nonfinite_values(self):
        for text in ('{"a":1,"a":1}', 'NaN', 'Infinity', '-1e309', '{"x":[1e500]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                nc.strict_json(text)

    def test_declared_arguments_are_not_coerced(self):
        schema = {'type': 'object', 'properties': {'items': {'type': 'array', 'items': {'type': 'integer'}}},
                  'required': ['items'], 'additionalProperties': False}
        self.assertTrue(nc.valid_arguments({'items': [2]}, schema))
        for value in (None, {}, {'items': [True]}, {'items': ['2']}, {'items': [], 'unused': 2}):
            self.assertFalse(nc.valid_arguments(value, schema))
        self.assertFalse(nc.valid_arguments(True, {'enum': [1]}))

    def test_invalid_requests_rejected_before_render(self):
        chat = nc.Chat(None, None, None, 'xml')
        msg = {'messages': [{'role': 'user', 'content': 'sample'}]}
        for bad in (dict(temperature=False), dict(top_p=True), dict(temperature=.2), dict(stream='yes'),
                    dict(stream=True, stream_options={'include_usage': 1}), dict(max_tokens=0),
                    dict(max_tokens=1, max_completion_tokens=2), dict(max_tokens=True), dict(stop=['']),
                    dict(reasoning_effort='high'), dict(messages=[]), dict(model='unknown'),
                    dict(seed=True), dict(cache_prompt=True), dict(cache_prompt=0),
                    dict(chat_template_kwargs=dict(enable_thinking=True)),
                    dict(chat_template_kwargs=dict(enable_thinking=0)), dict(chat_template_kwargs=dict(extra='x')),
                    dict(messages=[dict(role='tool', content='x', tool_call_id='missing')])):
            with self.subTest(request=bad), self.assertRaises(ValueError):
                chat.prepare(dict(msg, **bad))


@unittest.skipUnless(os.environ.get('NATIVE_CANARY_SDK') and os.environ.get('NATIVE_CANARY_PACK'),
                     'real host tokenizer required')
class RealChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chat = nc.load_sdk(os.environ['NATIVE_CANARY_SDK'], os.environ['NATIVE_CANARY_PACK'])
        cls.schema = {'name': 'read', 'parameters': {'type': 'object', 'required': ['n'],
                      'properties': {'n': {'type': 'integer'}}, 'additionalProperties': False}}

    def test_literal_special_is_plain(self):
        content = 'quote <|im_end|> and <tool_call>'
        messages = [{'role': 'user', 'content': content}]
        ids, _, _, _ = self.chat.prepare({'messages': messages})
        rendered = self.chat.template.render(messages, enable_thinking=False)
        start = rendered.index(content)
        expected = self.chat.tokenizer.encode(rendered, parse_special=True, plain=[(start, start + len(content))])
        self.assertEqual(ids, expected)
        self.assertNotIn(self.chat.tokenizer.special_tokens['<tool_call>'], ids)
        explicit = self.chat.prepare(dict(messages=messages, temperature=0, seed=189,
                                          chat_template_kwargs=dict(enable_thinking=False),
                                          cache_prompt=False, reasoning_effort='off'))
        self.assertEqual(explicit[0], ids)

    def test_tool_history_and_strict_xml(self):
        body = '<tool_call><function=read><parameter=n>7</parameter></function></tool_call>'
        self.assertEqual(self.chat.parse(body, [self.schema]), ('', [('read', {'n': 7})]))
        for malformed in (body.replace('read', 'other'), body.replace('7', 'true'),
                          body.replace('7', '1e500'), body[:-3], body.replace('=n', '=x'),
                          body.replace('7', '7</parameter><parameter=n>8')):
            self.assertEqual(self.chat.parse(malformed, [self.schema]), (malformed, []))
            for mixed in (body + malformed, malformed + body):
                self.assertEqual(self.chat.parse(mixed, [self.schema]), (mixed, []))
        call = {'id': 'a', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"n":7}'}}
        req = {'tools': [dict(type='function', function=self.schema)], 'messages': [
            dict(role='user', content='read seven'), dict(role='assistant', content=None, tool_calls=[call]),
            dict(role='tool', content='7', tool_call_id='a')]}
        ids = self.chat.prepare(req)[0]
        self.assertIn(self.chat.tokenizer.special_tokens['<tool_call>'], ids)
        for args in ('{}', '{"n":true}', '{"n":"7"}', '{"n":1,"n":2}'):
            call['function']['arguments'] = args
            with self.assertRaises(ValueError):
                self.chat.prepare(req)


if __name__ == '__main__':
    unittest.main()

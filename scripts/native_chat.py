"""Strict text-only OpenAI chat adapter for the opt-in native canary."""
import json
import math
import re
import sys
from pathlib import Path

VOCAB = 248320
CONTEXT = 262144
MAX_BODY = 2 * 1024 * 1024


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate key')
            result[key] = value
        return result
    def invalid(_):
        raise ValueError('invalid number')
    def number(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError('invalid number')
        return value
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid, parse_float=number)


def mark_deep(value, tags, frontend):
    if isinstance(value, str):
        return frontend._mark(value, tags)
    if isinstance(value, list):
        return [mark_deep(v, tags, frontend) for v in value]
    if isinstance(value, dict):
        return {mark_deep(k, tags, frontend): mark_deep(v, tags, frontend) for k, v in value.items()}
    return value


def valid_arguments(value, schema):
    """Check declared JSON types and required fields without coercing model output."""
    if not isinstance(schema, dict):
        return False
    kinds = schema.get('type')
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds is not None:
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            return False
        def matches(kind):
            return {'object': lambda: isinstance(value, dict),
                    'array': lambda: isinstance(value, list),
                    'string': lambda: isinstance(value, str),
                    'integer': lambda: type(value) is int,
                    'number': lambda: type(value) in (int, float),
                    'boolean': lambda: type(value) is bool,
                    'null': lambda: value is None}.get(kind, lambda: False)()
        if not any(matches(k) for k in kinds):
            return False
    if 'enum' in schema and (not isinstance(schema['enum'], list) or not any(type(value) is type(v) and value == v for v in schema['enum'])):
        return False
    if isinstance(value, dict):
        props = schema.get('properties', {})
        required = schema.get('required', [])
        if not isinstance(props, dict) or not isinstance(required, list) or any(not isinstance(k, str) or k not in value for k in required):
            return False
        for key, item in value.items():
            if key in props:
                if not valid_arguments(item, props[key]):
                    return False
            else:
                extra = schema.get('additionalProperties', True)
                if extra is not True and not valid_arguments(item, extra):
                    return False
    if isinstance(value, list) and 'items' in schema:
        return all(valid_arguments(item, schema['items']) for item in value)
    return True


def load_sdk(sdk, pack):
    root = Path(sdk).resolve()
    sys.path.insert(0, str(root))
    try:
        from tools.strata_tokenizer import Tokenizer
        from serve import frontend, toolformat
    finally:
        sys.path.pop(0)
    if any(not Path(m.__file__).resolve().is_relative_to(root)
           for m in (frontend, toolformat, sys.modules[Tokenizer.__module__])):
        raise ValueError('SDK modules were loaded from a different source tree')
    t = Path(pack) / 'tokenizer'
    config = json.loads((t / 'tokenizer.json').read_text(encoding='utf-8'))
    vocab = json.loads((t / 'vocab.json').read_text(encoding='utf-8'))
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        if type(index) is not int or not 0 <= index < len(tokens) or tokens[index] is not None:
            raise ValueError('invalid tokenizer vocabulary')
        tokens[index] = token
    if len(tokens) != VOCAB or any(x is None for x in tokens):
        raise ValueError('unexpected tokenizer vocabulary')
    tokenizer = Tokenizer(tokens, (t / 'merges.txt').read_text(encoding='utf-8').splitlines(),
                          json.loads((t / 'token_type.json').read_text()), config['pre'], config.get('special_ids'))
    template = frontend.ChatTemplate(t / 'chat_template.jinja')
    fmt = toolformat.tool_format(template.source)
    if fmt not in ('xml', 'json') or 'enable_thinking' not in template.source:
        raise ValueError('unsupported conversation template')
    return Chat(tokenizer, template, frontend, fmt)


class Chat:
    def __init__(self, tokenizer, template, frontend, fmt):
        self.tokenizer, self.template, self.frontend, self.fmt = tokenizer, template, frontend, fmt

    def prepare(self, req):
        if not isinstance(req, dict):
            raise ValueError('request must be an object')
        allowed = {'model', 'messages', 'tools', 'tool_choice', 'stream', 'stream_options', 'max_tokens',
                   'max_completion_tokens', 'temperature', 'top_p', 'reasoning_effort', 'stop',
                   'seed', 'cache_prompt', 'chat_template_kwargs'}
        if set(req) - allowed:
            raise ValueError('unsupported request field')
        if req.get('model', 'native-canary') != 'native-canary':
            raise ValueError('unknown model')
        if any(type(req.get(k, v)) not in (int, float) or req.get(k, v) != v
               for k, v in (('temperature', 0), ('top_p', 1))):
            raise ValueError('only greedy decoding is supported')
        if req.get('reasoning_effort', 'off') not in ('off', 'none'):
            raise ValueError('only reasoning effort off is supported')
        # The picker recovery client supplies these explicit controls. A seed
        # cannot change greedy decoding; this worker never shares prompt state.
        if type(req.get('seed', 0)) is not int or req.get('cache_prompt', False) is not False:
            raise ValueError('expected an integer seed and caching off')
        options = req.get('chat_template_kwargs', {})
        if (not isinstance(options, dict) or set(options) - {'enable_thinking'} or
                options.get('enable_thinking', False) is not False):
            raise ValueError('only thinking off is supported')
        if type(req.get('stream', False)) is not bool:
            raise ValueError('stream must be boolean')
        options = req.get('stream_options')
        if options is not None and (not req.get('stream') or not isinstance(options, dict) or
                                    options.keys() != {'include_usage'} or type(options['include_usage']) is not bool):
            raise ValueError('unsupported stream options')
        if 'max_tokens' in req and 'max_completion_tokens' in req:
            raise ValueError('choose one token limit')
        limit = req.get('max_completion_tokens', req.get('max_tokens', 256))
        if type(limit) is not int or not 1 <= limit <= 8192:
            raise ValueError('invalid token limit')
        stop = req.get('stop', [])
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list) or len(stop) > 4 or any(not isinstance(s, str) or not s or len(s) > 256 for s in stop):
            raise ValueError('invalid stop sequences')
        tools = req.get('tools', [])
        if not isinstance(tools, list):
            raise ValueError('tools must be a list')
        declarations = {}
        for tool in tools:
            if not isinstance(tool, dict) or set(tool) != {'type', 'function'} or tool['type'] != 'function':
                raise ValueError('only function tools are supported')
            fn = tool['function']
            if (not isinstance(fn, dict) or set(fn) - {'name', 'description', 'parameters'} or
                    not isinstance(fn.get('name'), str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', fn['name'])
                    or fn['name'] in declarations or not isinstance(fn.get('description', ''), str)):
                raise ValueError('invalid function declaration')
            schema = fn.get('parameters', {})
            if (not isinstance(schema, dict) or schema.get('type', 'object') != 'object' or
                    not isinstance(schema.get('properties', {}), dict) or
                    not all(isinstance(p, dict) for p in schema.get('properties', {}).values())):
                raise ValueError('invalid function schema')
            declarations[fn['name']] = schema
        if req.get('tool_choice', 'auto') not in ('auto', 'none'):
            raise ValueError('unsupported tool choice')
        if req.get('tool_choice') == 'none' and tools:
            raise ValueError('tool choice none with tools is unsupported')
        messages = req.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a non-empty list')
        pending = {}
        for i, m in enumerate(messages):
            if not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant', 'tool'):
                raise ValueError('invalid message role')
            role = m['role']
            if set(m) - ({'role', 'content', 'tool_calls'} if role == 'assistant' else {'role', 'content', 'tool_call_id'} if role == 'tool' else {'role', 'content'}):
                raise ValueError('unsupported message field')
            if role == 'system' and i != 0:
                raise ValueError('system message must be first')
            content = m.get('content')
            if not isinstance(content, str) and not (role == 'assistant' and content is None and m.get('tool_calls')):
                raise ValueError('only text content is supported')
            if role == 'assistant' and not (content or '').strip() and not m.get('tool_calls'):
                raise ValueError('empty assistant history is unsupported')
            if pending and role != 'tool':
                raise ValueError('missing tool results')
            if role == 'tool':
                cid = m.get('tool_call_id')
                if not isinstance(cid, str) or cid not in pending:
                    raise ValueError('unmatched tool result')
                del pending[cid]
            calls = m.get('tool_calls', [])
            if not isinstance(calls, list):
                raise ValueError('invalid tool calls')
            for call in calls:
                if not isinstance(call, dict) or set(call) != {'id', 'type', 'function'} or call['type'] != 'function' or not isinstance(call['id'], str) or not call['id'] or call['id'] in pending:
                    raise ValueError('invalid tool call')
                fn = call['function']
                if (not isinstance(fn, dict) or set(fn) != {'name', 'arguments'} or
                        not isinstance(fn['name'], str) or fn['name'] not in declarations or
                        not isinstance(fn['arguments'], str)):
                    raise ValueError('invalid tool call function')
                try:
                    args = strict_json(fn['arguments'])
                except (ValueError, RecursionError):
                    raise ValueError('invalid tool call arguments') from None
                if not isinstance(args, dict) or not valid_arguments(args, declarations[fn['name']]):
                    raise ValueError('invalid historical tool arguments')
                pending[call['id']] = fn['name']
        if pending or messages[-1]['role'] not in ('user', 'tool'):
            raise ValueError('conversation must end with user or completed tool results')
        converted, _, _ = self.frontend.openai_to_messages(req)
        # Preserve this request's declaration order, not the SDK's process-global order cache.
        schemas = [t['function'] for t in tools] or None
        tags = self.frontend.literal_tags(self.tokenizer.control_tokens)
        # Reject marker collisions rather than allowing user data to impersonate our sentinels.
        serialized = json.dumps([converted, schemas], ensure_ascii=False)
        if any(mark in serialized for mark in tags.values()):
            raise ValueError('reserved character in conversation')
        marked = mark_deep(converted, tags, self.frontend)
        marked_tools = mark_deep(schemas, tags, self.frontend)
        prompt = self.template.render(marked, tools=marked_tools, enable_thinking=False)
        prompt, plain = self.frontend.unmark_think_literals(prompt, tags)
        ids = self.tokenizer.encode(prompt, parse_special=True, plain=plain)
        if not ids or any(type(i) is not int or not 0 <= i < VOCAB for i in ids) or len(ids) + limit > CONTEXT:
            raise ValueError('conversation exceeds native context')
        return ids, limit, stop, schemas

    def parse(self, text, schemas):
        # Do not let the SDK's recovery heuristics turn malformed output into executable calls.
        if not schemas or '<tool_call>' not in text:
            return text, []
        names = {t['name']: t for t in schemas}
        calls, pieces, pos = [], [], 0
        pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.S)
        for m in pattern.finditer(text):
            before = text[pos:m.start()]
            body = m.group(1).strip()
            if '<tool_call>' in before or '</tool_call>' in before or '<tool_call>' in body:
                return text, []
            try:
                if self.fmt == 'json':
                    obj = strict_json(body)
                    if not isinstance(obj, dict) or set(obj) != {'name', 'arguments'} or not isinstance(obj['name'], str) or not isinstance(obj['arguments'], dict):
                        raise ValueError()
                    name, args = obj['name'], obj['arguments']
                else:
                    f = re.fullmatch(r'<function=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</function>', body, re.S)
                    if not f:
                        raise ValueError()
                    name, rest, args = f.group(1), f.group(2), {}
                    p = re.compile(r'\s*<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>', re.S)
                    while rest:
                        pm = p.match(rest)
                        if not pm or pm.group(1) in args:
                            raise ValueError()
                        raw = pm.group(2)
                        if raw.startswith('\n'):
                            raw = raw[1:]
                        if raw.endswith('\n'):
                            raw = raw[:-1]
                        prop = (names.get(name, {}).get('parameters') or {}).get('properties', {}).get(pm.group(1), {})
                        kind = self.frontend.declared_type(prop)
                        if kind == 'string' or kind is None or isinstance(kind, list) and 'string' in kind:
                            value = raw
                        else:
                            value = strict_json(raw)
                            if not valid_arguments(value, prop):
                                raise ValueError()
                        args[pm.group(1)] = value
                        rest = rest[pm.end():].strip()
                if name not in names or not valid_arguments(args, names[name].get('parameters', {})):
                    raise ValueError()
            except (ValueError, TypeError, KeyError, RecursionError):
                return text, []
            pieces.append(before)
            pos = m.end()
            calls.append((name, args))
        tail = text[pos:]
        if '<tool_call>' in tail or '</tool_call>' in tail:
            return text, []
        pieces.append(tail)
        return ''.join(pieces), calls


def main():
    """Optional real-pack tokenizer smoke; does not launch a native process."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--sdk-terminal', required=True)
    parser.add_argument('--pack', required=True)
    args = parser.parse_args()
    chat = load_sdk(args.sdk_terminal, args.pack)
    ids, _, _, _ = chat.prepare({'messages': [{'role': 'user', 'content': 'literal <|im_end|> and <tool_call>'}]})
    controls = chat.tokenizer.special_tokens
    plain = chat.tokenizer.encode('<|im_end|> and <tool_call>', parse_special=True,
                                  plain=[(0, len('<|im_end|> and <tool_call>'))])
    if controls['<|im_end|>'] in plain or controls['<tool_call>'] in plain:
        raise ValueError('literal special token was not encoded as text')
    print('tokenizer smoke passed; prompt tokens:', len(ids))


if __name__ == '__main__':
    main()

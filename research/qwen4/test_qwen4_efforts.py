#!/usr/bin/env python3
"""Post-deployment live smoke, infer only. Reserve the GPU/slot, install the staged
models.yml, then run: python3 -B test_qwen4_efforts.py --live

Exercises both directions of a tool exchange at each effort. No model switching,
service control, or requests to :8080. No prompts, keys, or reasoning are logged.
"""

import argparse
import http.client
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path


MODELS = {'qwen4-35b-a3b': 'qwen4-35b-a3b', 'qwen4-256k': 'qwen4-strata-256k'}
PROVIDER = os.environ.get('INFER_OMP_PROVIDER', 'infer')
LEVELS = ('off', 'low', 'high', 'xhigh')
SYSTEM = 'Use the read tool exactly once on the requested file. Then give only the value inside the file.'
FILE = 'proof.txt'
PROMPT = f'Use read on {FILE}. After receiving the result, reply with just the value, without quotes or explanation.'
TOOL = {'type': 'function', 'function': {'name': 'read', 'description': 'Read a text file by path.',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path'],
                       'additionalProperties': False}}}
TAGS = re.compile(r'</?(?:think|thinking|analysis|reasoning)(?:\s[^>]*)?>', re.I)


class Failure(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Failure(reason)


def check_output(level, reasoning, visible, count):
    require(isinstance(visible, str) and isinstance(reasoning, str), 'non-text provider output')
    require(not TAGS.search(visible), 'reasoning delimiter leaked into visible text')
    if level == 'off':
        require(reasoning == '', 'off returned reasoning content')
    if count is not None:
        require(type(count) is int and count >= 0, 'invalid reasoning token counter')
        require(level != 'off' or count == 0, 'off returned reasoning tokens')
    return bool(reasoning.strip())


def picker(key, method, path, timeout, body=None):
    # Fixed local picker; no redirects/proxies, no key in a URL or command line.
    with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=timeout)) as conn:
        conn.request(method, path, body=None if body is None else json.dumps(body).encode(),
                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        with conn.getresponse() as res:
            require(res.status == 200, f'{path}: HTTP {res.status}')
            data = json.load(res)
    require(isinstance(data, dict) and 'error' not in data, f'{path}: provider error or malformed JSON')
    return data


def check_target(key, timeout, model):
    status = picker(key, 'GET', '/status', timeout)
    require(status.get('engine') == 'local' and status.get('preset') == MODELS[model]
            and status.get('busy') is False and not status.get('switch_error'),
            f'picker must already be on {model}; not switching it')


def direct(level, key, work, nonce, timeout, model):
    kwargs = {'enable_thinking': level != 'off'}
    options = {'chat_template_kwargs': kwargs}
    if level != 'off':
        if model == 'qwen4-256k':
            options = {'reasoning_effort': level}
        else:
            kwargs['reasoning_effort'] = level
    elif model == 'qwen4-35b-a3b':
        # b12977 reports total completion_tokens, not reasoning_tokens. Spending the
        # only generated token on a visible digit leaves exactly zero for reasoning.
        proof = picker(key, 'POST', '/v1/chat/completions', timeout, {
            'model': model, 'messages': [{'role': 'user', 'content': 'What is 4+3? Reply with the digit only.'}],
            'chat_template_kwargs': kwargs, 'max_tokens': 1, 'temperature': 0, 'stream': False,
        })
        msg = proof['choices'][0]['message']
        require(proof['model'] == model and len(proof['choices']) == 1
                and proof['usage']['completion_tokens'] == 1 and msg['content'].strip() == '7'
                and not any(msg.get(k) for k in ('reasoning_content', 'reasoning', 'reasoning_text')),
                'off did not spend its single generated token on the visible answer')
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': PROMPT}]
    seen = False
    for turn in (1, 2):
        reply = picker(key, 'POST', '/v1/chat/completions', timeout, {
            'model': model, 'messages': messages, **options,
            'max_tokens': 16384, 'temperature': 0, 'tools': [TOOL], 'stream': False,
        })
        require(reply.get('model') in (model, MODELS[model]) and len(reply['choices']) == 1, 'wrong API model or choice count')
        choice, = reply['choices']
        msg = choice['message']
        require(msg.get('role') == 'assistant', 'missing assistant response')
        content = msg.get('content') or ''
        reasoning = msg.get('reasoning_content') or ''
        require(not msg.get('reasoning') and not msg.get('reasoning_text'), 'unexpected separate reasoning field')
        usage = reply['usage']
        require(usage['completion_tokens'] > 0, 'missing native completion usage')
        seen |= check_output(level, reasoning, content, (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'))
        calls = msg.get('tool_calls') or []
        if turn == 1:
            require(choice['finish_reason'] == 'tool_calls' and len(calls) == 1, 'expected one API tool call')
            call, = calls
            fn = call['function']
            require(bool(call['id']) and call['type'] == 'function' and fn['name'] == 'read'
                    and json.loads(fn['arguments']) == {'path': FILE}, 'invalid API tool identity or arguments')
            # Execute only the exact granted read. Preserve the real call ID and
            # reasoning_content in assistant history, not a synthesized tool turn.
            messages.extend([msg, {'role': 'tool', 'tool_call_id': call['id'], 'content': (work / FILE).read_text()}])
        else:
            require(choice['finish_reason'] == 'stop' and not calls and content.strip() == nonce,
                    'API assistant did not return the actual tool result cleanly')
    require(level == 'off' or seen, 'no nonempty API reasoning_content at enabled effort')


def omp(level, work, nonce, timeout, model):
    cmd = ['omp', '--model', f'{PROVIDER}/{model}', '--thinking', level, '--mode', 'json', '--offline',
           '--no-session', '--no-title', '--no-context-files', '--no-tools', '--tools', 'read',
           '--system-prompt', SYSTEM, '-p', PROMPT]
    proc = subprocess.run(cmd, cwd=work, capture_output=True, timeout=2 * timeout, check=False)
    require(proc.returncode == 0, f'OMP exit {proc.returncode} (provider output withheld)')
    require(not re.search(rb'(?:\b400\b|jinja|template exception)', proc.stderr, re.I), 'OMP reported a template/400 error')
    messages, executions = [], []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event['type'] == 'message_end' and event['message']['role'] == 'assistant':
            messages.append(event['message'])
        elif event['type'] == 'tool_execution_end':
            executions.append(event)
        elif event['type'] == 'message_update' and event['assistantMessageEvent']['type'] == 'error':
            raise Failure('OMP provider stream error')
    require(len(messages) == 2 and len(executions) == 1, 'expected two OMP assistant turns and one tool execution')
    seen = False
    for i, msg in enumerate(messages):
        require((msg.get('api'), msg.get('provider'), msg.get('model')) == ('openai-completions', PROVIDER, model),
                'wrong OMP provider, API or model')
        require(not msg.get('errorMessage') and msg['stopReason'] == ('toolUse' if i == 0 else 'stop'),
                'wrong OMP finish reason or provider error')
        blocks = msg['content']
        require(all(b['type'] in ('text', 'thinking', 'toolCall') for b in blocks), 'unexpected OMP content type')
        thoughts = [b for b in blocks if b['type'] == 'thinking']
        require(all(b.get('thinkingSignature') == 'reasoning_content' for b in thoughts if b['thinking']),
                'OMP reasoning did not come from provider reasoning_content')
        visible = ''.join(b['text'] for b in blocks if b['type'] == 'text')
        seen |= check_output(level, ''.join(b['thinking'] for b in thoughts), visible, msg['usage'].get('reasoningTokens'))
        calls = [b for b in blocks if b['type'] == 'toolCall']
        if i == 0:
            require(len(calls) == 1 and calls[0]['name'] == 'read' and calls[0]['arguments'] == {'path': FILE},
                    'wrong OMP tool call or arguments')
            call_id = calls[0]['id']
            done, = executions
            require(call_id and done.get('toolCallId') == call_id and done.get('toolName') == 'read'
                    and done.get('isError') is False, 'OMP read did not execute successfully')
            require(any(nonce in b['text'] for b in done['result']['content'] if b['type'] == 'text'),
                    'OMP tool result did not contain the private fixture value')
        else:
            require(not calls and visible.strip() == nonce, 'OMP final answer did not return the actual tool result cleanly')
    require(level == 'off' or seen, 'no nonempty OMP provider reasoning_content at enabled effort')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', required=True, action='store_true', help='confirm the picker GPU is reserved for this smoke')
    parser.add_argument('--timeout', type=int, default=600, help='seconds per completion (default: 600)')
    parser.add_argument('--model', choices=MODELS, default='qwen4-35b-a3b')
    args = parser.parse_args()
    require(args.timeout > 0, 'timeout must be positive')
    key = os.environ.get('INFER_PICKER_API_KEY')
    if not key:
        key = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']
    require(isinstance(key, str) and key.strip(), 'no picker key available')
    with tempfile.TemporaryDirectory(prefix='qwen4-efforts-') as tmp:
        work = Path(tmp)
        for level in LEVELS:
            for transport in ('API', 'OMP'):
                print(f'{level:5} {transport}:', end=' ', flush=True)
                check_target(key, args.timeout, args.model)
                nonce = 'Q' + secrets.token_hex(8).upper()
                (work / FILE).write_text(nonce + '\n')
                if transport == 'API':
                    direct(level, key, work, nonce, args.timeout, args.model)
                else:
                    omp(level, work, nonce, args.timeout, args.model)
                print('PASS', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Failure as exc:
        sys.exit(f'FAIL: {exc}')
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException, subprocess.TimeoutExpired) as exc:
        sys.exit(f'FAIL: {type(exc).__name__} (check picker status, OMP setup, response schema and timeout)')

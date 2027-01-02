"""Run the same four synthetic code reviews at widths 1/2/4, then a blind merge."""

import json
import math
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple


_PROVIDER = 'wave'
_HOME = '/home/agent'
_AGENT = _HOME + '/.omp/agent'
_SYSTEM = 'Inspect only the named file with one read tool call. Reply in the requested format, no prose.'


class _Task(NamedTuple):
    file: str
    source: str
    prompt: str
    answer: str


def _review(file, tag, limit, op, first):
    source = (f'TAG = "{tag}"\nLIMIT = {limit}\n\n'
              f'def defer(pending):\n    return pending {op} LIMIT\n')
    prompt = (f'Use read with path "{file}:raw". What is the smallest nonnegative integer pending '
              'for which defer returns True? Return only TAG:integer using the tag value, no quotes.')
    return _Task(file, source, prompt, f'{tag}:{first}')


_REVIEWS = (
    _review('ingest.py', 'kite', 11, '>', 12),
    _review('export.py', 'reed', 8, '>=', 8),
    _review('notify.py', 'pine', 15, '>=', 15),
    _review('archive.py', 'elm', 9, '>', 10),
)


def _handoff(answers):
    # Never substitute oracle answers or pass arbitrary model text into the next session.
    if len(answers) != len(_REVIEWS) or not all(
            a and re.fullmatch(r'[a-z]{1,8}:[0-9]{1,3}', a) for a in answers):
        return None
    return _Task('findings.txt', '\n'.join(answers) + '\n',
                 'Use read with path "findings.txt:raw". Sort all four TAG:integer pairs by increasing '
                 'numeric value. Return all pairs unchanged on one line, comma-separated, no spaces.',
                 'reed:8,elm:10,kite:12,pine:15')


def _port(url):
    match = re.fullmatch(r'http://127\.0\.0\.1:([1-9][0-9]{4})/v1', url)
    if not match or not 32768 <= int(match[1]) <= 65535:
        raise ValueError('expected an explicit ephemeral loopback /v1 endpoint')
    return match[1]


def _config(root, url, alias):
    compat = {'supportsDeveloperRole': False, 'maxTokensField': 'max_tokens',
              'thinkingFormat': 'openai', 'supportsReasoningEffort': True,
              'extraBody': {'temperature': 0, 'seed': 173, 'reasoning_effort': 'low'}}
    model = {'id': alias, 'reasoning': True, 'input': ['text'], 'maxTokens': 192,
             'contextWindow': 16384, 'compat': compat}
    provider = {'baseUrl': url, 'type': 'llama.cpp', 'api': 'openai-completions',
                'apiKey': 'GLIMMER_WAVE_KEY', 'authHeader': True, 'models': [model]}
    settings = {'disabledProviders': ['ollama', 'llama.cpp', 'lm-studio'], 'retry': {'enabled': False},
                'read': {'summarize': {'enabled': False}}, 'readLineNumbers': False,
                'toolInterceptor': {'enabled': True, 'rules': [
                    {'tools': ['read'], 'pattern': r'[/\\~;]|\.\.', 'message': 'Use a bare filename.'}]}}
    (root / 'models.yml').write_text(json.dumps({'providers': {_PROVIDER: provider}}))
    (root / 'config.yml').write_text(json.dumps(settings))
    (root / 'passwd').write_text(f'agent:x:{os.getuid()}:{os.getgid()}::{_HOME}:/no-shell\n')


def _launcher(root, omp, port):
    # --offline alone does not stop provider discovery or URL reads. Permit only
    # the trial TCP port, and expose neither host homes nor the parent checkout.
    return [
        sys.executable, '-I', '-S', '-B', Path(__file__).resolve().with_name('_omp_landlock.py'), port,
        '--die-with-parent', '--unshare-user', '--unshare-pid', '--unshare-ipc',
        '--unshare-uts', '--cap-drop', 'ALL', '--proc', '/proc', '--dev', '/dev',
        '--ro-bind', '/usr/lib', '/usr/lib', '--ro-bind', '/lib', '/lib',
        '--ro-bind', '/lib64', '/lib64', '--ro-bind', root / 'passwd', '/etc/passwd',
        '--ro-bind', omp, '/app/omp', '--tmpfs', '/tmp', '--tmpfs', '/home', '--dir', _AGENT,
        '--ro-bind', root / 'models.yml', _AGENT + '/models.yml',
        '--ro-bind', root / 'config.yml', _AGENT + '/config.yml',
    ]


def _text(blocks):
    return ''.join(b['text'] for b in blocks if b['type'] == 'text').strip()


def _grade(output, task, model):
    """Return a status and only a response backed by the requested OMP read."""
    messages, executions, starts = [], [], []
    try:
        for line in output.splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            kind = ev['type']
            if kind == 'auto_retry_start' or (kind == 'message_update' and
                                             ev['assistantMessageEvent']['type'] == 'error'):
                return 'stream_error', None
            if kind == 'message_end' and ev['message']['role'] == 'assistant':
                msg = ev['message']
                if (msg['api'], msg['provider'], msg['model']) != ('openai-completions', _PROVIDER, model):
                    return 'wrong_model', None
                if msg.get('errorMessage') or any(b['type'] not in ('thinking', 'toolCall', 'text')
                                                  for b in msg['content']):
                    return 'invalid_message', None
                messages.append(msg)
            if kind == 'tool_execution_start':
                starts.append((ev['toolName'], ev['toolCallId']))
            if kind == 'tool_execution_end':
                if len(messages) >= 2:
                    return 'late_read', None
                executions.append(ev)
        if [m['stopReason'] for m in messages] != ['toolUse', 'stop'] or len(executions) != 1:
            return 'turn_count', None
        first, final = messages
        calls = [b for b in first['content'] if b['type'] == 'toolCall']
        if len(calls) != 1 or any(b['type'] == 'toolCall' for b in final['content']):
            return 'tool_count', None
        call, done = calls[0], executions[0]
        args = call['arguments']
        if (call['name'] != 'read' or not call['id'] or args.keys() - {'path', 'i'}
                or not isinstance(args.get('i', ''), str) or args.get('path') not in (task.file, task.file + ':raw')
                or (starts and starts != [('read', call['id'])])
                or done['toolName'] != 'read' or done['toolCallId'] != call['id'] or done['isError'] is not False):
            return 'wrong_read', None
        if _text(done['result']['content']) != task.source.strip():
            return 'wrong_evidence', None
        answer = _text(final['content'])
        return ('ok' if answer == task.answer else 'wrong_answer'), answer
    except (ValueError, KeyError, TypeError, AttributeError):
        return 'invalid_events', None


def _collect(proc, deadline, started):
    # The first stdout event includes CLI startup, not model time-to-first-token.
    output, errors = bytearray(), bytearray()
    first = None
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, output)
        selector.register(proc.stderr, selectors.EVENT_READ, errors)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not (ready := selector.select(remaining)):
                return 'timeout', output, errors, first
            for key, _ in ready:
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                if key.data is output and first is None:
                    first = time.monotonic() - started
                key.data.extend(chunk)
                if len(output) + len(errors) > 4 * 1024 * 1024:
                    return 'output_limit', output, errors, first
    try:
        rc = proc.wait(timeout=deadline - time.monotonic())
    except subprocess.TimeoutExpired:
        return 'timeout', output, errors, first
    return ('exit' if rc else 'ok'), output, errors, first


def _diagnose(work, task, key, errors, output):
    # Outside both read-only mounts. Never return event contents in the report.
    path = work / (task.file + '.omp.log')
    token = key.encode()
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as log:
        for header, data in ((b'--- stderr ---\n', errors), (b'\n--- events ---\n', output)):
            log.write(header)
            log.write(data.replace(token, b'[redacted]') if token in data else data)


def _run(task, repo, model, launcher, env, start, deadline, work):
    started = time.monotonic()
    report = {'file': task.file, 'start_s': started - start, 'ok': False}
    if started >= deadline:
        return dict(report, status='not_started', wall_s=0), None
    cmd = [*launcher, '--ro-bind', repo, '/repo', '--chdir', '/repo', '--',
           '/app/omp', '--cwd', '/repo', '--model', f'{_PROVIDER}/{model}', '--thinking', 'low',
           '--no-session', '--no-title', '--offline', '--no-context-files', '--no-rules', '--no-skills',
           '--no-tools', '--tools', 'read', '--approval-mode', 'always-ask', '--mode', 'json',
           '--max-time', str(math.ceil(deadline - started)), '--system-prompt', _SYSTEM, '-p', task.prompt]
    with subprocess.Popen(cmd, cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            status, output, errors, first = _collect(proc, deadline, started)
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
    answer = None
    if status == 'ok':
        status, answer = _grade(output, task, model)
    if status != 'ok':
        _diagnose(work, task, env['GLIMMER_WAVE_KEY'], errors, output)
    report.update(status=status, ok=status == 'ok', rc=proc.returncode, first_event_s=first,
                  wall_s=time.monotonic() - started)
    return report, answer


def _score(model, clients, workers, answers, worker_wall, coordinator, answer, wall):
    # A coordinator can preserve every reported value yet sort incorrectly,
    # or faithfully propagate a worker's error. Neither earns a verified time.
    faithful = answer is not None and sorted(answer.split(',')) == sorted(answers)
    passed = sum(w['ok'] for w in workers)
    ok = passed == len(workers) and faithful and coordinator['ok']
    return {'model': model, 'clients': clients, 'workers': list(workers), 'worker_passes': passed,
            'worker_wall_s': worker_wall, 'coordinator': coordinator, 'handoff_fidelity': faithful,
            'ok': ok, 'wall_s': wall, 'verified_task_wall_s': wall if ok else None}


def run_wave(base_url, model, key, work, *, clients=2, timeout=360) -> dict:
    """Measure one fixed workload, including all OMP startups, under a single wall deadline."""
    port = _port(base_url)
    if model not in ('glimmer', 'qwen4-iq4-xs', 'qwen4-strata-256k'):
        raise ValueError('expected glimmer, qwen4-iq4-xs or qwen4-strata-256k')
    if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9._~+/-]+=*', key):
        raise ValueError('expected a transient bearer token')
    if type(clients) is not int or clients not in (1, 2, 4):
        raise ValueError('worker width must be 1, 2 or 4')
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('expected a finite positive timeout')
    info = work.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077
            or work.resolve() != work.absolute() or any(work.iterdir())):
        raise ValueError('expected an empty private work directory')
    omp = shutil.which('omp')
    if not omp:
        raise FileNotFoundError('standalone omp required')
    env = {'HOME': _HOME, 'PI_CODING_AGENT_DIR': _AGENT, 'PATH': '/app', 'TMPDIR': '/tmp',
           'LANG': 'C.UTF-8', 'USER': 'agent', 'PI_INTENT_TRACING': '0', 'GLIMMER_WAVE_KEY': key}
    with tempfile.TemporaryDirectory(dir=work.resolve()) as temp:
        root = Path(temp)
        _config(root, base_url, model)
        launcher = _launcher(root, Path(omp).resolve(strict=True), port)
        repo = root / 'repo'
        repo.mkdir()
        for task in _REVIEWS:
            (repo / task.file).write_text(task.source)
        start = time.monotonic()
        deadline = start + timeout
        with ThreadPoolExecutor(max_workers=clients) as pool:
            futures = [pool.submit(_run, task, repo, model, launcher, env, start, deadline, work)
                       for task in _REVIEWS]
            workers, answers = zip(*(f.result() for f in futures))
        worker_wall = time.monotonic() - start
        merge = _handoff(answers)
        coordinator = answer = None
        if merge:
            inbox = root / 'inbox'
            inbox.mkdir()
            (inbox / merge.file).write_text(merge.source)
            coordinator, answer = _run(merge, inbox, model, launcher, env, start, deadline, work)
        return _score(model, clients, workers, answers, worker_wall, coordinator, answer, time.monotonic() - start)

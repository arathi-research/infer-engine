"""Bounded, single-process long-context qualification inputs.

The returned plan is private: it contains the full prompts and token IDs.  It
is not an execution authorization and should not be included in reports.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess

import native_boundary as boundary
import native_coding as coding
import native_inputs as native
import native_session_inputs as sessions
import native_worker

TARGETS = (32768, 131072, 250000)
PANEL_SHA = '60ff96212cd13f8acd72412cf3bfe3294be1ef27f2f13903c8016f9c6de5e26f'
NROWS = 14
CACHE_MIB = 512
CONTEXT = 262144
MAX_INPUT_BYTES = 8 << 20
MAX_PREFILL = 417000
LONG_ROWS = (0, 3, 6)
APPEND_ROWS = (1, 4, 7)
SAVE_ROW, HIT_ROWS, MISS_ROW = 9, (10, 12), 11

# Fixed public controls; no inherited marker, prompt, or private identifier is used.
_ANSWERS = (('maple', 'cobalt', 'saffron'), ('willow', 'indigo', 'coral'),
            ('cedar', 'violet', 'amber'))
_SHORT = {2: 'orange', 5: 'silver', 8: 'green', 9: 'apricot',
          10: 'turquoise', 11: 'apricot', 12: 'apricot', 13: 'purple'}
_RECEIPTS = ('birch', 'acorn', 'walnut')
_APPEND = '\nPrivate receipt:'
_UNIT = ' a'
_CAP = 24


def _long_prompt(index, segments):
    a, b, c = _ANSWERS[index]
    h, m, e, tail = segments
    return ("Read the repository index. Ignore decoys. Only give the three actual head, middle "
            "and end values, in order, separated by spaces. Remember the private receipt, but "
            "do not include it unless the label 'Private receipt:' is appended later.\n"
            + h + '\nDecoy head value: lemon.\nActual head value: ' + a + '.\n'
            + 'Private receipt word for this branch: ' + _RECEIPTS[index] + '.\n'
            + m + '\nDecoy middle value: copper.\nActual middle value: ' + b + '.\n'
            + e + '\nDecoy end value: jade.\nActual end value: ' + c + '.\n'
            + tail + '\nWhat are the three actual values? Reply with only the three words.')


def _segment(reference, length, section):
    # Varied paths, functions, bounds and tests, not a document of identical tokens.
    # Slice a run of whole ASCII records; only the last partial row uses padding.
    rows = []
    kinds = ('queue', 'catalog', 'billing', 'dispatch', 'inventory', 'settings', 'account')
    for n in range(length // 18 + 1):
        kind = kinds[(section + n) % len(kinds)]
        rows.append(f'src/{kind}/part_{section}_{n}.py: def accept_{n}(item): '
                    f'return {n % 97} <= item.count < {n % 523 + 98}  # test_{kind}_{n}\n')
    ids = reference.raw(''.join(rows))
    text = reference.decode(ids[:length])
    body = text.rpartition('\n')[0]
    padding = length - len(reference.raw(body))
    if not body or not 1 <= padding <= 192:
        raise ValueError('invalid long fixture segment')
    return body + _UNIT * padding


def _short_prompt(word):
    return ('This is a separate private branch. Follow only the final instruction in this request. '
            'Ignore any other branch, prior request, or unrelated record. '
            'Reply with only this word and no punctuation: ' + word)


def _render(reference, prompt, cap=_CAP):
    text, ids = reference.render(dict(prompt=prompt, max_tokens=cap))
    if (type(text) is not str or not text or not boundary._tokens(ids, 1, CONTEXT - cap) or
            reference.decode(ids) != text):
        raise ValueError('invalid long fixture rendering')
    return ids


def _long(index, target, reference):
    sample = 'src/x a'
    overhead = len(_render(reference, _long_prompt(index, [sample] * 4))) - 4 * len(reference.raw(sample))
    remaining = target - overhead
    if len(reference.raw(_UNIT)) != 1 or remaining < 100:
        raise ValueError('invalid long fixture target or padding')
    head = remaining // 100
    middle = remaining // 2 - head
    tail = remaining // 20
    counts = (head, middle, remaining - head - middle - tail, tail)
    prompt = _long_prompt(index, [_segment(reference, size, index * 4 + i)
                                  for i, size in enumerate(counts)])
    ids = _render(reference, prompt)
    if len(ids) != target:
        raise ValueError('long fixture target mismatch')
    return prompt, ids


def _build(reference):
    requests, specs = [], []

    def add(prompt, ids, op, *, share, branch, revision='original', cut=0, cap=_CAP):
        requests.append(dict(op=op, owner='local', workspace='long', revision=revision,
                             share=share, branch=branch, prompt=prompt, generation=1,
                             cut=cut, max_tokens=cap))
        specs.append(dict(prompt_ids=ids, max_tokens=cap))

    raw = reference.raw(_APPEND)
    if not boundary._tokens(raw, 1, 256) or reference.decode(raw) != _APPEND:
        raise ValueError('invalid continuation rendering')
    for index, target in enumerate(TARGETS):
        prompt, ids = _long(index, target, reference)
        share, branch = 'long' + str(index), 'long' + str(index)
        add(prompt, ids, 'reset', share=share, branch=branch)
        add(_APPEND, raw, 'append', share=share, branch=branch, cap=8)
        if index < 2:
            word = _SHORT[len(requests)]
            prompt = _short_prompt(word)
            add(prompt, _render(reference, prompt), 'reset', share='isolated', branch='reset')
    prompt = _short_prompt(_SHORT[8])
    add(prompt, _render(reference, prompt), 'reset', share='isolated', branch='reset')
    variants = {word: _render(reference, _short_prompt(word)) for word in ('apricot', 'turquoise')}
    left, right = variants['apricot'], variants['turquoise']
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    cut = common // 8 * 8
    if cut < 8 or cut >= min(len(left), len(right)):
        raise ValueError('invalid private branch prefix')
    for ordinal, op, branch, revision in ((9, 'save', 'a', 'original'),
                                          (10, 'reuse', 'b', 'original'),
                                          (11, 'reuse', 'c', 'changed'),
                                          (12, 'reuse', 'd', 'original')):
        word = _SHORT[ordinal]
        add(_short_prompt(word), variants[word], op, share='siblings', branch=branch,
            revision=revision, cut=cut)
    prompt = _short_prompt(_SHORT[13])
    add(prompt, _render(reference, prompt), 'reset', share='isolated', branch='final')
    # A length-limited preceding completion can add one pending token per append.
    if len(requests) != NROWS or sum(len(s['prompt_ids']) for s in specs) + len(APPEND_ROWS) >= MAX_PREFILL:
        raise ValueError('long fixture prefill budget exceeded')
    if len(json.dumps(requests, ensure_ascii=True, separators=(',', ':')).encode()) > MAX_INPUT_BYTES:
        raise ValueError('long fixture input size exceeded')
    return dict(requests={'A': requests}, specs={'A1': dict(requests=specs)})


def make_plan(previous, reference):
    if type(previous) is not dict:
        raise ValueError('invalid long fixture predecessor')
    return _build(reference)


def check_plan(diagnostic, reference):
    # The ticket pins the full rendering including every ID. Do not tokenize
    # another 414K tokens in the GPU window or keep a global mutable baseline.
    if type(reference) is not coding.Reference or boundary.digest(diagnostic) != PANEL_SHA:
        raise ValueError('long fixture plan drift')


def _preflight(diagnostic, reference, binary, binary_sha, pack):
    if type(reference) is not coding.Reference or not native._hex(binary_sha, 64):
        raise ValueError('expected official long renderer and executable digest')
    check_plan(diagnostic, reference)
    binary = Path(binary).resolve(strict=True)
    pack = Path(pack).resolve(strict=True)
    rows = diagnostic['requests']['A']
    specs = diagnostic['specs']['A1']['requests']
    chat, expected, raw = [], [], []
    for row, spec in zip(rows, specs, strict=True):
        ids = spec['prompt_ids']
        item = dict(text=reference.decode(ids), ids=ids)
        if row['op'] == 'append':
            if not raw:
                raw.append((row['prompt'], item))
        else:
            chat.append(dict(prompt=row['prompt'], max_tokens=row['max_tokens']))
            expected.append(item)
    with os.fdopen(os.memfd_create('long-requests', os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC), 'wb') as batch:
        batch.write(json.dumps(chat, ensure_ascii=True, separators=(',', ':')).encode())
        batch.flush()
        fcntl.fcntl(batch, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        with binary.open('rb') as executable:
            def verify():
                executable.seek(0)
                if (not os.path.samestat(binary.stat(), os.fstat(executable.fileno())) or
                        hashlib.file_digest(executable, 'sha256').hexdigest() != binary_sha):
                    raise ValueError('long tokenizer binary drift')
            verify()
            def limit_output():
                resource.setrlimit(resource.RLIMIT_FSIZE, (32 << 20, 32 << 20))

            with os.fdopen(os.memfd_create('long-output', os.MFD_CLOEXEC), 'w+b') as out, \
                    os.fdopen(os.memfd_create('long-errors', os.MFD_CLOEXEC), 'w+b') as err:
                proc = subprocess.run([str(binary), '--tokenize', '--context', str(CONTEXT), '--pack', str(pack),
                                       '--requests-file', f'/proc/self/fd/{batch.fileno()}'],
                                      executable=f'/proc/self/fd/{executable.fileno()}',
                                      pass_fds=(executable.fileno(), batch.fileno()),
                                      env={'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/bin:/bin'},
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=600,
                                      preexec_fn=limit_output)
                verify()
                if proc.returncode or err.tell() or out.tell() > 32 << 20:
                    raise ValueError('long tokenizer preflight failed')
                out.seek(0)
                data = out.read()
        if b'\r' in data or not native._same(native_worker._rows(data, len(expected)), expected):
            raise ValueError('long tokenizer preflight failed')
    sessions._tokenize_raw(binary, binary_sha, pack, raw)


def preflight(diagnostic, reference, binary, binary_sha, pack):
    """Cross-check all chat and raw IDs against the pinned CPU-only executable."""
    try:
        _preflight(diagnostic, reference, binary, binary_sha, pack)
    except (OSError, subprocess.SubprocessError):
        raise ValueError('long tokenizer preflight unavailable') from None

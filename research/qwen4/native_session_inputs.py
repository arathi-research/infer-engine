"""Private fixture and linked-tokenizer preflight for the session comparison."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import native_boundary as boundary
import native_coding as coding
import native_inputs as native
import native_worker

NROWS = 13
CACHE_MIB = 512
_RAW_OPS = ('replay', 'append')
_CONTEXT = 262144
_INHERITED = (0, 2, 1, 7, 10)


def _build(marker, reference):
    if not native._hex(marker, 12):
        raise ValueError('invalid session marker')

    arithmetic = dict(prompt=native._ARITHMETIC, max_tokens=24)
    marker_request = dict(prompt='Reply with only this exact code, without punctuation or explanation: ' + marker,
                          max_tokens=24)
    capped = dict(arithmetic, max_tokens=1)
    repair = coding.prepare(*coding.CASE)

    def render(request, *, private=False):
        text, ids = reference.render(request)
        if (type(text) is not str or not text or not boundary._tokens(ids, 1, _CONTEXT - request['max_tokens']) or
                (marker in text.lower()) != private):
            raise ValueError('invalid session chat rendering')
        return ids

    arithmetic_ids = render(arithmetic)
    marker_ids = render(marker_request, private=True)
    if not native._same(render(capped), arithmetic_ids) or marker in reference.decode(marker_ids[:8]).lower():
        raise ValueError('invalid session control tokens')
    repair_ids = render(repair)
    requests = {'A': [], 'B': []}
    specs = []

    def add(request, ids, a, b, cut=0, *, share='arithmetic', branch='private-a', revision='original'):
        if cut >= len(ids):
            raise ValueError('session cut has no suffix')
        row = dict(owner='private', workspace='session', revision=revision, share=share, branch=branch,
                   generation=1, cut=cut, **request)
        requests['A'].append(dict(row, op=a))
        requests['B'].append(dict(row, op=b))
        specs.append(dict(prompt_ids=ids, max_tokens=request['max_tokens']))

    def continuation(text):
        ids = reference.raw(text)
        if not boundary._tokens(ids, 1, _CONTEXT - 8) or reference.decode(ids) != text:
            raise ValueError('invalid session continuation tokens')
        add(dict(prompt=text, max_tokens=8), ids, *_RAW_OPS)

    add(arithmetic, arithmetic_ids, 'split', 'restore', 8, branch='arithmetic-seed')
    add(arithmetic, arithmetic_ids, 'split', 'reuse', 8)
    add(marker_request, marker_ids, 'split', 'reuse', 8, share='marker', branch='private-b', revision='isolated')
    add(arithmetic, arithmetic_ids, 'split', 'reuse', 8)
    add(arithmetic, arithmetic_ids, 'split', 'reuse', 8, revision='changed')
    add(arithmetic, arithmetic_ids, 'reset', 'reset')
    continuation(' + ')
    add(capped, arithmetic_ids, 'reset', 'reset')
    continuation(' sum')
    add(arithmetic, arithmetic_ids, 'split', 'reuse', 8)
    add(repair, repair_ids, 'split', 'save', 960, share='library', branch='library-cold')
    add(repair, repair_ids, 'split', 'reuse', 960, share='library', branch='library-warm')
    add(arithmetic, arithmetic_ids, 'reset', 'reset')
    return dict(marker=marker, requests=requests, specs={arm: dict(requests=specs) for arm in native.ORDER})


def _plain(request):
    return dict(prompt=request['prompt'], max_tokens=request['max_tokens'])


def make_plan(previous, reference):
    """Use the authenticated #201 diagnostic inherited unchanged by #203."""
    if type(previous) is not dict:
        raise ValueError('invalid inherited session diagnostic')
    diagnostic = _build(previous.get('marker'), reference)
    requests = [_plain(diagnostic['requests']['A'][i]) for i in _INHERITED]
    specs = previous.get('specs')
    if (not native._same(previous.get('requests'), requests) or type(specs) is not dict or
            specs.keys() != diagnostic['specs'].keys()):
        raise ValueError('changed inherited session controls')
    for arm, spec in diagnostic['specs'].items():
        expected = [spec['requests'][i] for i in _INHERITED]
        if type(specs[arm]) is not dict or not native._same(specs[arm].get('requests'), expected):
            raise ValueError('changed inherited session tokens')
    return diagnostic


def check_plan(diagnostic, reference):
    """Rebuild the fixture; the owner authenticates the diagnostic and predecessor digests."""
    if type(diagnostic) is not dict or not native._same(diagnostic, _build(diagnostic.get('marker'), reference)):
        raise ValueError('session plan drift')


def _tokenize_raw(path, digest, pack, raw):
    with path.open('rb') as binary:
        def verify():
            binary.seek(0)
            if (not os.path.samestat(path.stat(), os.fstat(binary.fileno())) or
                    hashlib.file_digest(binary, 'sha256').hexdigest() != digest):
                raise ValueError('session tokenizer binary drift')

        verify()
        for text, expected in raw:
            proc = subprocess.run([str(path), '--tokenize', '--raw', '--pack', str(pack), '--prompt', text],
                                  executable=f'/proc/self/fd/{binary.fileno()}', pass_fds=(binary.fileno(),),
                                  env={'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/bin:/bin'}, stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=30)
            verify()
            if (proc.returncode or proc.stderr or len(proc.stdout) > native_worker.MAX_OUTPUT or
                    b'\r' in proc.stdout or not native._same(native_worker._rows(proc.stdout, 1), [expected])):
                raise ValueError('raw session tokenizer preflight failed')


def _preflight(diagnostic, reference, binary, binary_sha, pack, check, *, raw_ops=()):
    if type(reference) is not coding.Reference or not native._hex(binary_sha, 64):
        raise ValueError('expected official session renderer and executable digest')
    check(diagnostic, reference)
    binary = Path(binary).resolve(strict=True)
    pack = Path(pack).resolve(strict=True)
    chat, expected_chat, raw = [], [], []
    for request, spec in zip(diagnostic['requests']['A'], diagnostic['specs']['A1']['requests'], strict=True):
        ids = spec['prompt_ids']
        expected = dict(text=reference.decode(ids), ids=ids)
        if request['op'] in raw_ops:
            raw.append((request['prompt'], expected))
        else:
            chat.append(_plain(request))
            expected_chat.append(expected)
    with os.fdopen(os.memfd_create('requests', os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC), 'wb') as batch:
        batch.write(json.dumps(chat, allow_nan=False).encode())
        batch.flush()
        fcntl.fcntl(batch, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        native._tokenize(binary, binary_sha, pack, batch.fileno(), expected_chat)
    if raw_ops:
        _tokenize_raw(binary, binary_sha, pack, raw)


def preflight(diagnostic, reference, binary, binary_sha, pack):
    """Authenticate chat and raw tokens with the pinned host renderer and executable."""
    _preflight(diagnostic, reference, binary, binary_sha, pack, check_plan, raw_ops=_RAW_OPS)

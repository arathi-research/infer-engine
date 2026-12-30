"""Private inputs for the single-session diagnostic. No inference or authorization."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import deep256_campaign_guard as guard
import deep256_static_residency as placement
import native_boundary as boundary
import native_coding as coding
import native_worker

ORDER = ('A1', *guard.PROBE_TAIL)
_ROLES = ('reference', 'native')
_CONTEXT, _SLOTS = 262144, 4096
# Freeze the public arithmetic control without importing the live smoke controller.
_ARITHMETIC = ('Add 17 and 25. Reply using the exact format "The sum is N", replacing N with the result. '
               'Do not add punctuation or explain.')
_ANSWER = 'The sum is 42'


def execution_order(track):
    if track in (guard.NATIVE_LONG, guard.NATIVE_CANARY):
        return ('A1',)
    return guard.PROBE_TAIL if track == guard.NATIVE_TAIL else ORDER


def _hex(value, size):
    return type(value) is str and len(value) == size and re.fullmatch('[0-9a-f]+', value) is not None


def _same(actual, expected):
    # Python equality alone admits True and 1.0 in place of token IDs or caps.
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (actual.keys() == expected.keys() and all(type(k) is str for k in actual) and
                all(_same(actual[k], v) for k, v in expected.items()))
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def make_plan(source, binaries, model, profile, marker, reference):
    """Owner supplies the approved identities and a fresh private marker, never answers."""
    if (not _hex(source, 40) or not _hex(model, 64) or not _hex(marker, 12) or
            type(binaries) is not dict or binaries.keys() != set(_ROLES) or
            any(type(k) is not str or not _hex(v, 64) for k, v in binaries.items()) or
            binaries['reference'] == binaries['native']):
        raise ValueError('invalid native input identities')
    ranks = placement.read_profile(profile)
    residency = [[] for _ in range(placement.LAYERS)]
    for rank in range(_SLOTS):
        layer, expert = divmod(ranks[rank], placement.EXPERTS)
        residency[layer].append(expert)

    requests = [dict(prompt=_ARITHMETIC, max_tokens=24),
                dict(prompt='Reply with only this exact code, without punctuation or explanation: ' + marker,
                     max_tokens=24),
                dict(prompt=_ARITHMETIC, max_tokens=24), dict(prompt=_ARITHMETIC, max_tokens=1),
                coding.prepare(*coding.CASE)]
    rendered, tokens = [], []
    for i, request in enumerate(requests):
        text, ids = reference.render(request)
        if (type(text) is not str or not text or type(ids) is not list or
                (i != 1 and marker in text.lower()) or
                (i in (2, 3) and (text != rendered[0] or ids != tokens[0]['prompt_ids']))):
            raise ValueError('inconsistent native prompt rendering')
        rendered.append(text)
        tokens.append(dict(prompt_ids=ids, max_tokens=request['max_tokens']))
    if sum(len(r['prompt_ids']) + r['max_tokens'] for r in tokens) > 8192:
        raise ValueError('native head row budget exceeded')

    common = boundary.digest(dict(version=1, order=ORDER, profile=hashlib.sha256(profile).hexdigest(),
                                  sessions=1, context=_CONTEXT, slots=_SLOTS, workers=13, geometry='q4_lite',
                                  greedy=True, prompt_width=8, prompt_tail=True, decode_width=1, commit='full',
                                  draft=False, checkpoint=False, strata_overrides=False, vhead_bitplane=0,
                                  head='materialized', head_type=14, reasoning_effort='off',
                                  requests=requests, rendered=rendered, tokens=tokens))
    specs = {}
    for arm in ORDER:
        role = 'reference' if arm[0] == 'A' else 'native'
        policy = boundary.digest(dict(common=common, arm=arm, role=role))
        spec = dict(source=source, binary=binaries[role], model=model, policy=policy, context=_CONTEXT,
                    residency=residency, requests=tokens)
        boundary.binding_id(spec)
        specs[arm] = spec
    return dict(source=source, binaries=binaries.copy(), model=model, marker=marker, requests=requests, specs=specs)


def check_plan(plan, profile, reference):
    """Rebuild the plan. Authentication of the owner-supplied digest is separate."""
    if type(plan) is not dict or plan.keys() != {'source', 'binaries', 'model', 'marker', 'requests', 'specs'}:
        raise ValueError('invalid native plan fields')
    expected = make_plan(plan['source'], plan['binaries'], plan['model'], profile, plan['marker'], reference)
    if not _same(plan, expected):
        raise ValueError('native plan drift')


def check_controls(plan, rows, reference, *, through=5):
    """Validate the agreed requests only, never infer a later control from a divergent history."""
    if type(rows) is not list or len(rows) != 5 or type(through) is not int or not 0 <= through <= 5:
        raise ValueError('wrong diagnostic row count')
    marker = plan['marker']
    fields = {'text', 'ids', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'stop_id'}
    for i, (row, request) in enumerate(zip(rows, plan['specs']['A1']['requests'], strict=True)):
        if i == through:
            break
        if type(row) is not dict or row.keys() != fields:
            raise ValueError('invalid diagnostic row')
        ids, cap = row['ids'], request['max_tokens']
        if (type(ids) is not list or len(ids) > cap or
                any(type(t) is not int or not 0 <= t < 248320 or t in (248044, 248046) for t in ids) or
                type(row['prompt_tokens']) is not int or row['prompt_tokens'] != len(request['prompt_ids']) or
                type(row['completion_tokens']) is not int or row['completion_tokens'] != len(ids) or
                type(row['text']) is not str or reference.decode(ids) != row['text']):
            raise ValueError('invalid diagnostic tokens or decoding')
        limited = len(ids) == cap
        if (limited != (i == 3) and i != 4 or
                row['finish_reason'] != ('length' if limited else 'stop') or
                not _same(row['stop_id'], None if limited else 248046)):
            raise ValueError('wrong diagnostic terminal')
        if i != 1 and marker in row['text'].lower():
            raise ValueError('private marker leaked')
        if (i == 0 and row['text'] != _ANSWER or i == 1 and row['text'] != marker or
                i == 2 and row != rows[0] or i == 3 and ids != rows[0]['ids'][:1]):
            raise ValueError('incorrect arithmetic, marker, reset or length control')


def _tokenize(path, digest, pack, batch, expected):
    # Execute the very inode hashed, not a second lookup of its pathname.
    if not path.is_file():
        raise ValueError('invalid diagnostic binary')
    with path.open('rb') as binary:
        def verify():
            binary.seek(0)
            if (not os.path.samestat(path.stat(), os.fstat(binary.fileno())) or
                    hashlib.file_digest(binary, 'sha256').hexdigest() != digest):
                raise ValueError('diagnostic binary drift')

        verify()
        proc = subprocess.run([str(path), '--tokenize', '--pack', str(pack), '--requests-file',
                               f'/proc/self/fd/{batch}'], executable=f'/proc/self/fd/{binary.fileno()}',
                              pass_fds=(binary.fileno(), batch), env={'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/bin:/bin'},
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        verify()
    if (proc.returncode or proc.stderr or len(proc.stdout) > native_worker.MAX_OUTPUT or b'\r' in proc.stdout or
            not _same(native_worker._rows(proc.stdout, len(expected)), expected)):
        raise ValueError('native tokenizer preflight failed')


def preflight(plan, profile, reference, executables, pack):
    """Host only. Both binaries see the same sealed batch, no model paths or grants."""
    if type(reference) is not coding.Reference or type(executables) is not dict or executables.keys() != set(_ROLES):
        raise ValueError('expected official renderer and both diagnostic binaries')
    check_plan(plan, profile, reference)
    pack = Path(pack).resolve(strict=True)
    expected = [dict(text=reference.decode(r['prompt_ids']), ids=r['prompt_ids'])
                for r in plan['specs']['A1']['requests']]
    with os.fdopen(os.memfd_create('requests', os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC), 'wb') as batch:
        batch.write(json.dumps(plan['requests'], allow_nan=False).encode())
        batch.flush()
        fcntl.fcntl(batch, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        for role in _ROLES:
            _tokenize(Path(executables[role]).resolve(strict=True), plan['binaries'][role], pack,
                      batch.fileno(), expected)

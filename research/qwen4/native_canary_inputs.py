"""Authenticate the independent HTTP render against the frozen host tokenizer."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys

import deep256_campaign_guard as guard
import native_canary_cases as api
import native_canary_projects as projects
import native_coding
import native_long_inputs

NROWS = api.NROWS + projects.NROWS
PANEL_SHA = '1eb1d6555c9919ed1833ae2aacf03d49f17f38f0bf9d866cd90fcbb4334d02d7'
_HERE = Path(__file__).resolve().parent
_SCRIPTS = _HERE.parents[1]/'scripts'
SOURCES = (_SCRIPTS/'native_canary.py', _SCRIPTS/'native_chat.py', _HERE/'native_canary_http.py')


@lru_cache(maxsize=1)
def _adapter(sdk, pack):
    sys.path.insert(0, str(_SCRIPTS))
    try:
        import native_canary
        import native_chat
    finally:
        sys.path.pop(0)
    if (Path(native_canary.__file__).resolve(), Path(native_chat.__file__).resolve()) != SOURCES[:2]:
        raise ValueError('canary scripts not loaded from the approved source tree')
    return native_canary, native_chat.load_sdk(sdk, pack)


def adapter(pack):
    sdk = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/strata/repo/terminal'
    return _adapter(sdk, Path(pack))


def make_plan(previous, reference):
    # The predecessor must be the full pinned fixture. No HTTP request uses
    # an answer, a cache entry or any other state from the previous worker.
    native_long_inputs.check_plan(previous, reference)
    cases = api.requests(reference)
    repairs = projects.requests(reference)
    specs = [dict(prompt_ids=row['prompt_ids'], max_tokens=row['body']['max_tokens'])
             if 'finish' in row else dict(status=row['status']) for row in cases]
    for request in repairs:
        limit = request['max_tokens']
        _, ids = reference.render(dict(prompt=request['messages'][0]['content'], max_tokens=limit))
        specs.append(dict(prompt_ids=ids, max_tokens=limit))
    result = dict(requests={'A': cases + repairs}, specs={'A1': dict(requests=specs)})
    if guard.digest(result) != PANEL_SHA:
        raise ValueError('changed HTTP qualification inventory')
    return result


def preflight(diagnostic, reference, binary, binary_sha, pack):
    if type(reference) is not native_coding.Reference or guard.digest(diagnostic) != PANEL_SHA:
        raise ValueError('unapproved HTTP fixture or renderer')
    with Path(binary).open('rb') as exe:
        if hashlib.file_digest(exe, 'sha256').hexdigest() != binary_sha:
            raise ValueError('changed HTTP worker')
    module, chat = adapter(pack)
    for i, (row, spec) in enumerate(zip(diagnostic['requests']['A'],
                                        diagnostic['specs']['A1']['requests'], strict=True)):
        if 'prompt_ids' not in spec:
            continue
        request = row['body'] if i < api.NROWS else row
        ids, limit, stops, _ = chat.prepare(module.strict_json(module._json(request)))
        if ids != spec['prompt_ids'] or limit != spec['max_tokens'] or stops:
            raise ValueError('API adapter prompt or budget drift')

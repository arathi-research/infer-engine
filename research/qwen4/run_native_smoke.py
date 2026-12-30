#!/usr/bin/env python3
"""One-shot standalone inference with separately authorized paging controls."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys

import deep256_campaign_guard as guard
from deep256_campaign_profile import Profile
import deep256_panel as panel
import native_headroom
import native_worker

ISSUE, TRACK, BRANCH = 189, guard.NATIVE_CLI, 'epoch/189-native-engine'
PAGING_ISSUE, PAGING_BRANCH = 191, 'epoch/191-native-paging'
PRESSURE_ISSUE, PRESSURE_BRANCH = 195, 'epoch/195-native-pressure'
RESERVE_ISSUE, RESERVE_BRANCH = 197, 'epoch/197-native-reserve'
STUDIES = {ISSUE: BRANCH, PAGING_ISSUE: PAGING_BRANCH, PRESSURE_ISSUE: PRESSURE_BRANCH,
           RESERVE_ISSUE: RESERVE_BRANCH}
PRESSURE_STUDIES = (PRESSURE_ISSUE, RESERVE_ISSUE)
PRESSURE_PLAN = '1a697fd6ee4efce02710b9004afa18091967643877abdaef7c9204662806c284'
PRESSURE_PREP = '01b1a80437421ac0981f93a00c9011f598e1b02806b4d2e4e71c80ff400c0e70'
ORIGINAL_PLAN = '3e20f335118363489b0aa9e3e700ee8e98014117b4148e0a709e8034adbc0c56'
ORIGINAL_OUTPUT = 'bbc108612fd6ed77aa57694ca17d382787eaac19eb206cd0a04099b87b31b538'
ORIGINAL_RECEIPTS = {
    'native-cli.jsonl': '26448434b66a29c9df2d7490a0d89a39b1a30cef14c57ff19137310d57b7ae44',
    'comparison/paging.json': '3fb05e529854b98e14595ccc6cae197d2ec81715f67ed9655b9d2ae24e9e443a',
    'comparison/native-worker/output.jsonl': ORIGINAL_OUTPUT,
    'recovery/verified.json': '186b8e020f4d7a38cb8c80e6b61fe487611b976d3aaaaf0adc91b614386900b6',
}
PAGING_PLAN = 'df284f9bf36703b0a0fb06672b7258cc68aaffa343470677b6a6b7ebbc59be15'
PAGING_RETURN = '3276d3b432f8c0b5c9f1004915e0c63d2c37daff28a680264ba3d013e90aaccf'
PAGING_RECEIPTS = {
    'attempt.json': '800ad8bb5aa8163b836a348e0d70f689730cbf4ad433729d12f074da0643eb06',
    'native-cli.json': 'ec460d8d7527384ec7a03a3449db048a85510adabe29754f6ae511f590019837',
    'native-cli.jsonl': '3f843d6dac6f2b10e6f22ea7a37f1f57d058a9c2ee4514780712ab588a6d4fdf',
    'comparison/paging.json': 'ac22a137a47d0fcbea62ee5c5bc8dab1ee02c85119167cd104a98d9572517d78',
    'comparison/native-worker/output.jsonl': ORIGINAL_OUTPUT,
    'comparison/verified.json': '4d9f5ba7b75be3230603ba24a4f278f484ccff19b6b95c064b45505b87eae4b5',
    'recovery/stock.json': 'fc45af429360a559941203621bcd6394ea9537c80fcb2b158d246963f14a3ab5',
    'recovery/pollers.json': '5a39cdb4462ed8415106218ff7708552d761a0838771375c0d9ba4ad43f9c12b',
}
STOCK_SHA = '154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3'
TRUNK_SHA = '2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7'
PLE_SHA = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'
STOCK_ARM = 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram'
CONTEXT, WORKERS, SLOTS = 262144, 13, 4096
MINIMUM_S = 201  # Leave time for the stock ten-sample drain before the 185 s worker gate.
VOCAB, STOPS = 248320, (248044, 248046)
CASES = (
    ('Add 17 and 25. Reply using the exact format "The sum is N", replacing N with the result. '
     'Do not add punctuation or explain.', 'The sum is 42'),
    ('Inventory: A17 = copper bell; B23 = violet lantern. What is the item for B23? '
     'Return only the two words naming the item, with no punctuation.', 'violet lantern'),
)
TOKENIZER_FILES = ('chat_template.jinja', 'merges.txt', 'vocab.json', 'tokenizer.json', 'token_type.json')
PUBLIC_PROMPT, PUBLIC_ANSWER = 'Reply with exactly these two words and no punctuation: picker ready', 'picker ready'


def requests():
    return [*(dict(prompt=prompt, max_tokens=24) for prompt, _ in (*CASES, CASES[0])),
            dict(prompt=CASES[0][0], max_tokens=1)]


def worker_args(run, cfg):
    def path(flag):
        args = cfg['args']
        guard.require(args.count(flag) == 1 and args.index(flag) + 1 < len(args), 'unbound stock model input')
        p = Path(args[args.index(flag) + 1])
        guard.require(p.is_absolute(), 'stock model input is not absolute')
        return str(p)

    return ['--pack', path('--pack'), '--native', path('--native'), '--ple-gguf', path('--ple-gguf'),
            '--context', str(CONTEXT), '--workers', str(WORKERS), '--expert-slots', str(SLOTS),
            '--requests-file', str(run/'requests.json'), '--guarded']


def _ids(value):
    return isinstance(value, list) and bool(value) and all(type(i) is int and 0 <= i < VOCAB for i in value)


def validate_rows(rows, expected):
    need = panel.need
    fields = {'text', 'ids', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'stop_id'}
    all_requests = requests()
    need(isinstance(rows, list) and len(rows) == len(expected) == len(all_requests), 'wrong native case count')
    for i, (row, want, request) in enumerate(zip(rows, expected, all_requests, strict=True)):
        need(isinstance(row, dict) and row.keys() == fields, f'native case {i + 1}: invalid output schema')
        ids, n, k = row['ids'], row['prompt_tokens'], row['completion_tokens']
        need(_ids(ids) and all(token not in STOPS for token in ids) and type(n) is type(k) is int and
             n == want['prompt_tokens'] and 0 < n < CONTEXT and k == len(ids),
             f'native case {i + 1}: invalid token ids or counts')
        need(ids == want['ids'] and row['text'] == want['text'], f'native case {i + 1}: exact answer mismatch')
        if request['max_tokens'] > 1:
            need(row['finish_reason'] == 'stop' and type(row['stop_id']) is int and row['stop_id'] in STOPS and
                 1 < k < request['max_tokens'], f'native case {i + 1}: missing multi-token EOS completion')
        else:
            need(row['finish_reason'] == 'length' and row['stop_id'] is None and k == 1 and
                 ids == rows[0]['ids'][:1] and n == rows[0]['prompt_tokens'], 'native length control mismatch')
    need(rows[0]['ids'] != rows[1]['ids'] and rows[0]['text'] != rows[1]['text'], 'independent results are not distinct')
    need(rows[2] == rows[0], 'repeated native completion or EOS changed after the independent request')


def validate_plan(saved, current, sha, now):
    guard.require(guard.digest(saved) == sha == guard.digest(current), 'native smoke plan or input drift')
    at = saved['at']
    guard.require(guard._time(at) and at <= now <= at + guard.LIFETIME - guard.limit(TRACK),
                  'stale native smoke plan or boot clock rollback')


def _durable(path, data):
    text = json.dumps(data, sort_keys=True, allow_nan=False) + '\n'
    with path.open('x') as out:
        os.fchmod(out.fileno(), 0o400)
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sealed(path):
    guard.owned(path, mode=0o400)
    return panel._json(path.read_text())


def _freeze_requests(run):
    path = run/'requests.json'
    if os.path.lexists(path):
        guard.require(guard.digest(_sealed(path)) == guard.digest(requests()), 'unsealed or different native requests')
    else:
        _durable(path, requests())


@contextmanager
def _registration(run, root, *, freeze, issue=ISSUE):
    guard.require(issue in STUDIES, 'unregistered native study')
    guard.private(run, root, issue)
    # Serialize registration across all issue directories, not only the requested one.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = ('admission.json', 'attempt.json', TRACK+'.json', TRACK+'.jsonl', 'comparison', 'recovery', 'decision.json')
        if issue == PRESSURE_ISSUE:
            guard.require(not any(root.glob(f'public-{RESERVE_ISSUE}-????????/after-191.json')),
                          'prior headroom study superseded')
        for sibling in root.glob(f'public-{issue}-????????'):
            for name in ('plan.json', *names):
                if os.path.lexists(sibling/name):
                    guard.require(sibling == run and not freeze and name == 'plan.json',
                                  'native smoke already registered or attempted')
        yield
    finally:
        os.close(fd)


class SmokeLedger(guard.Ledger):
    total = guard.limit(TRACK)
    caps = {TRACK: total}

    def __init__(self, run, attempt, plan):
        super().__init__(run/(TRACK+'.jsonl'), plan['boot'], [guard.initial(plan['boot'], plan['at'])])
        self.attempt = attempt
        self.prev = guard.digest(attempt)

    def reserve(self, issue, track, plan):
        guard.require(issue in STUDIES and
                      (issue, track, plan) == (self.attempt['issue'], TRACK, self.attempt['plan']),
                      'wrong native reservation scope')
        # The interruption starts before the pollers are paused. Charge that time too.
        guard.require(self.attempt['at'] <= guard.clock() < self.attempt['at'] + self.total - guard.RESERVE,
                      'native interruption exhausted before reservation')
        return self._append('reserve', self.attempt['at'], issue=issue, track=track, plan=plan, seconds=self.total)


def _stamp(path):
    resolved = path.resolve(strict=True)
    st = resolved.stat()
    guard.require(stat.S_ISREG(st.st_mode) and st.st_size > 0, 'invalid native smoke input')
    return [str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _stream_sha(path, size):
    # Linux 6.14+ RWF_DONTCACHE. Unlike FADV_DONTNEED, leave pre-existing
    # hot pages alone. Fail preflight on unsupported filesystems or short EOF.
    flags = getattr(os, 'RWF_DONTCACHE', 0x80)
    block = memoryview(bytearray(1 << 20))
    digest = hashlib.sha256()
    with path.open('rb', buffering=0) as stream:
        offset = 0
        while offset < size:
            n = os.preadv(stream.fileno(), [block[:size-offset]], offset, flags)
            guard.require(n > 0, 'truncated native smoke input')
            digest.update(block[:n])
            offset += n
    return digest.hexdigest()


def _bindings(h, paths):
    result = {}
    for path in sorted(paths):
        before = _stamp(path)
        size = before[3]
        sha = _stream_sha(path, size) if size >= 64 << 20 else h.guard.sha(path)
        guard.require(before == _stamp(path), 'native smoke input changed while hashing')
        result[str(path)] = dict(stamp=before, sha=sha)
    return result


def _unchanged(plan):
    guard.require(all(_stamp(Path(path)) == binding['stamp'] for path, binding in plan['inputs'].items()),
                  'native smoke inputs changed after hashing')


def _reference(terminal, tokenizer):
    frontend = panel._local('serve.frontend', terminal)
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    sys.path.append(str(terminal.parents[1]/'pack-venv/lib'/version/'site-packages'))
    try:
        ref = panel._local('strata_tokenizer', terminal/'tools')
    finally:
        sys.path.pop()
    template = frontend.ChatTemplate(tokenizer/'chat_template.jinja')
    vocab = json.loads((tokenizer/'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    cfg = json.loads((tokenizer/'tokenizer.json').read_text())
    tok = ref.Tokenizer(tokens, (tokenizer/'merges.txt').read_text().split('\n'),
                        json.loads((tokenizer/'token_type.json').read_text()), cfg['pre'],
                        cfg.get('special_ids') or None, normalizer=cfg.get('normalizer'))
    prompt_ids, expected = [], []
    def render(prompt):
        return template.render([dict(role='user', content=prompt)], reasoning_effort='off')

    sentinel = 'NATIVE SMOKE USER FIELD'
    reference = render(sentinel)
    guard.require(reference.count(sentinel) == 1, 'ambiguous reference prompt span')
    start = reference.index(sentinel)
    prefix, suffix = reference[:start], reference[start + len(sentinel):]
    for prompt, answer in CASES:
        rendered = render(prompt)
        guard.require(rendered == prefix + prompt + suffix, 'unexpected reference chat rendering')
        ids = tok.encode(rendered, parse_special=True, plain=[(start, start + len(prompt))])
        answer_ids = tok.encode(answer)
        guard.require(_ids(ids) and _ids(answer_ids) and len(answer_ids) > 1 and tok.decode(answer_ids) == answer,
                      'invalid installed reference tokenization')
        prompt_ids.append(ids)
        expected.append(dict(prompt_tokens=len(ids), ids=answer_ids, text=answer))
    first = expected[0]['ids'][:1]
    return [*prompt_ids, prompt_ids[0], prompt_ids[0]], [
        *expected, expected[0], dict(prompt_tokens=len(prompt_ids[0]), ids=first, text=tok.decode(first))]


def _preflight(binary, argv, terminal):
    pack = Path(argv[1])
    prompt_ids, expected = _reference(terminal, pack/'tokenizer')
    proc = subprocess.run([str(binary), '--tokenize', '--pack', str(pack), '--requests-file', argv[-2]],
                          env={'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': ''}, timeout=30,
                          stdin=subprocess.DEVNULL, capture_output=True, check=False)
    guard.require(proc.returncode == 0 and not proc.stderr, 'native tokenizer preflight failed')
    rows = [panel._json(line) for line in proc.stdout.splitlines()]
    guard.require(len(rows) == len(prompt_ids) and all(
        isinstance(row, dict) and row.keys() == {'ids', 'text'} and isinstance(row['text'], str) and
        _ids(row['ids']) and row['ids'] == ids for row, ids in zip(rows, prompt_ids)),
        'native tokenizer differs from installed reference')
    return dict(prompt_ids=guard.digest(prompt_ids), expected=expected)


def _scope_sample(h, expected=None):
    # This is the coordinator's terminal, not the isolated worker. Old swap may remain charged.
    group = h.guard.pidgroup(os.getpid())
    stat = h.hr.group_stat(group, None, local_sandbox=True)
    guard.require(stat['status'] == 'observed' and stat['memory.swap.max'] == '0',
                  'terminal swap prevention not active')
    scope = [group, stat['device'], stat['inode']]
    guard.require(expected is None or expected == scope, 'terminal scope changed')
    return dict(scope=scope, at=guard.clock(), charged=stat['memory.swap.current'],
                oom=stat['memory.events']['oom'], **stat['memory.stat'])


def _match_previous(plan, previous, returned):
    guard.require(plan['predecessor'] == returned['owner'] and plan['router'] == returned['router'],
                  'not the verified native handback')
    # Only the run directory moves. Compare all external files by digest as well
    # as the native executable, request file, reference tokens and exact arguments.
    def recipe(p):
        root = Path(p['run'])
        files = {path: data['sha'] for path, data in p['inputs'].items()}
        local = [files.pop(str(root/name)) for name in ('infer-engine', 'requests.json')]
        args = p['argv'].copy()
        index = args.index('--requests-file') + 1
        guard.require(args[index] == str(root/'requests.json'), 'unbound native request file')
        del args[index]
        return [p['boot'], p['cfg'], p['binary'], p['binary_sha256'], p['tokens'], args, local, files]

    guard.require(guard.digest(recipe(plan)) == guard.digest(recipe(previous)), 'changed native workload')


def _prior(h, previous, issue, digest, receipts):
    guard.private(previous, h.D, issue)
    prior = _sealed(previous/'plan.json')
    guard.require(guard.digest(prior) == digest and prior['run'] == str(previous) and
                  not os.path.lexists(previous/'decision.json'), 'wrong native plan or disposition')
    for name, sha in receipts.items():
        path = previous/name
        guard.owned(path)
        guard.require(h.guard.sha(path) == sha, f'changed #{issue} evidence')
    return prior


def _bind_paging(h, plan, previous):
    original = _prior(h, previous, ISSUE, ORIGINAL_PLAN, ORIGINAL_RECEIPTS)
    _match_previous(plan, original, _sealed(previous/'recovery/verified.json'))
    plan['repeat'] = dict(parent=ORIGINAL_PLAN, journal=ORIGINAL_RECEIPTS['native-cli.jsonl'],
                          output=ORIGINAL_OUTPUT, scope=_scope_sample(h)['scope'])


def _study(previous, paging, pressure=None):
    if pressure is not None:
        guard.require(previous is not None and paging is not None, 'incomplete native history')
        return RESERVE_ISSUE
    if paging is not None:
        guard.require(previous is not None, 'both prior native studies required')
        return PRESSURE_ISSUE
    return ISSUE if previous is None else PAGING_ISSUE


def _pressure_parent(h, run, previous, paging):
    prior = _prior(h, paging, PAGING_ISSUE, PAGING_PLAN, PAGING_RECEIPTS)
    # #191 had a rejected timing and a separately attested handback. Never
    # fabricate a missing controller receipt or substitute the #189 owner.
    recorded = prior['repeat']
    _bind_paging(h, prior, previous)
    guard.require(prior['repeat'] == recorded and not os.path.lexists(paging/'recovery/verified.json'),
                  'changed previous scope or controller disposition')
    proof = run/'after-191.json'
    returned = _sealed(proof)
    stock = _sealed(paging/'recovery/stock.json')
    guard.require(h.guard.sha(proof) == PAGING_RETURN and stock['lane'] == 'idle' and
                  all(returned[k] == stock[k] for k in ('owner', 'router', 'alias')) and
                  returned['owner']['boot'] == h.rt.boot_id(), 'unverified independent handback')
    return prior, returned


def _reserve_parent(h, pressure, prior, returned):
    before = _prior(h, pressure, PRESSURE_ISSUE, PRESSURE_PLAN,
                    {'headroom.json': PRESSURE_PREP, 'after-191.json': PAGING_RETURN})
    _match_previous(before, prior, returned)
    guard.require(before['repeat']['parent'] == PAGING_PLAN and
                  before['repeat']['scope'] == prior['repeat']['scope'] and
                  before['repeat']['preparation'] == guard.digest(_sealed(pressure/'headroom.json')) and
                  not any(os.path.lexists(pressure/k) for k in ('attempt.json', TRACK+'.json',
                          TRACK+'.jsonl', 'comparison', 'recovery')), 'prior ticket is not unattempted')
    return before


def _plan(h, run, at, owner_sha, binary_sha, *, previous=None, paging=None, pressure=None, prepare=False):
    from deep256_retry_manifest import RELEASE, RELEASE_SHA

    def git(*args):
        return subprocess.check_output(['git', '-C', h.R.parents[1], *args], text=True, timeout=10).strip()

    issue = _study(previous, paging, pressure)
    guard.require(git('branch', '--show-current') == STUDIES[issue] and
                  not git('status', '--porcelain', '--untracked-files=all'), 'unapproved branch or dirty smoke source')
    revision = git('rev-parse', 'HEAD')
    guard.require(shutil.disk_usage(run).free >= 16 << 30 and h.guard.sha(RELEASE) == RELEASE_SHA and
                  h.native.qwen4_strata_selected_arm(h.MODEL) == STOCK_ARM, 'disk reserve or sealed stock drift')
    cfg = h.control()
    boot = h.rt.boot_id()
    binary = run/'infer-engine'
    guard.owned(binary)
    guard.require(os.access(binary, os.X_OK), 'native binary is not executable')
    argv = worker_args(run, cfg)
    pack, trunk, ple = map(Path, (argv[1], argv[3], argv[5]))
    terminal = h.S/'repo/terminal'
    if paging is not None:
        prior, returned = _pressure_parent(h, run, previous, paging)
        scope = prior['repeat']['scope']
        if pressure is not None:
            prior = _reserve_parent(h, pressure, prior, returned)
        if prepare and not os.path.lexists(run/'headroom.json'):
            with h.guard.locks(shared_switch=False):
                guard.Lane(h.coord, run, h.MODEL).check(idle=True)
                row, owner = h.admit()
                h.attest(row, cfg, STOCK_SHA, profile=Profile.SOLO)
                guard.require(owner == returned['owner'] and guard.digest(owner) == owner_sha and
                              h._router_owner() == returned['router'], 'preparation owner changed')
                if pressure is not None:
                    import native_reserve
                    guard.require(cfg == prior['cfg'] and argv[:6] == prior['argv'][:6], 'changed weight inputs')
                    receipt = native_reserve.prepare(h, scope, row['gpu_pids'][0], prior)
                else:
                    original = _sealed(previous/'plan.json')
                    guard.require(guard.digest(original) == ORIGINAL_PLAN, 'original loader bindings changed')
                    old_binary, last_binary, dense = previous/'infer-engine', paging/'infer-engine', pack/'dense.bin'
                    candidates = [(path, binding['inputs'][str(path)]['stamp']) for path, binding in
                                  ((old_binary, original), (last_binary, prior), (dense, prior))]
                    receipt = native_headroom.prepare(h, scope, row['gpu_pids'][0], (str(trunk), str(ple)), candidates)
                _durable(run/'headroom.json', receipt)
        headroom = _sealed(run/'headroom.json')
        guard.require(headroom['after']['host']['free'] >= native_headroom.FLOOR, 'missing file headroom')
    external = {Path(m.__file__) for m in (h.rt, h.coord)}
    sealed = {h.APP/'scripts'/name: binding['sha256'] for name, binding in h.guard.load(RELEASE)['files'].items()}
    files = {binary, run/'requests.json', Path(cfg['exe']), Path(sys.executable), RELEASE, trunk, ple,
             *(pack/name for name in ('dense.bin', 'index.txt', 'native_experts.txt', 'expert-profile-40x256.bin')),
             *(pack/'tokenizer'/name for name in TOKENIZER_FILES),
             *(terminal/name for name in ('tools/strata_tokenizer.py', 'serve/__init__.py',
                                          'serve/frontend.py', 'serve/toolformat.py')),
             *(Path(cfg['lib_dirs'][0])/lib for lib in ('libcudart.so.12', 'libcublas.so.12', 'libcublasLt.so.12')),
             Path('/usr/bin/systemd-run'), Path('/usr/bin/env'),
             *(Path.home()/'dev/infer-deploy/bin'/name for name in ('status', 'verify-sealed-sync')), *external, *sealed}
    bindings = _bindings(h, files)
    guard.require(all(bindings[str(path)]['sha'] == sha for path, sha in sealed.items()) and
                  bindings[str(binary)]['sha'] == binary_sha and bindings[cfg['exe']]['sha'] == STOCK_SHA and
                  bindings[str(trunk)]['sha'] == TRUNK_SHA and bindings[str(ple)]['sha'] == PLE_SHA and
                  guard.digest(_sealed(run/'requests.json')) == guard.digest(requests()),
                  'unpinned native executable, stock, model weights, or requests')
    tokens = _preflight(binary, argv, terminal)
    with h.guard.locks(shared_switch=False):
        guard.Lane(h.coord, run, h.MODEL).check(idle=True)
        row, owner = h.admit()
        h.attest(row, cfg, STOCK_SHA, profile=Profile.SOLO)
        router = h._router_owner()
    guard.require(guard.digest(owner) == owner_sha and owner['boot'] == boot == h.rt.boot_id(),
                  'unexpected stock owner or boot')
    plan = dict(schema=1, run=str(run), issue=issue, track=TRACK, at=at, boot=boot, predecessor=owner,
                owner_sha256=owner_sha, router=router, revision=revision, cfg=cfg, binary=STOCK_SHA,
                profile=Profile.SOLO.name, seconds=guard.limit(TRACK), recovery=guard.RESERVE, minimum_s=MINIMUM_S,
                native_binary=str(binary), binary_sha256=binary_sha, argv=argv, inputs=bindings, tokens=tokens)
    if paging is not None:
        _match_previous(plan, prior, returned)
        plan['repeat'] = dict(parent=guard.digest(prior), journal=PAGING_RECEIPTS['native-cli.jsonl'], scope=scope,
                              output=ORIGINAL_OUTPUT, handback=PAGING_RETURN, preparation=guard.digest(headroom))
    elif previous is not None:
        _bind_paging(h, plan, previous)
    return plan


def _public_result(response, models):
    need = guard.require
    need(isinstance(response, dict) and response.get('model') in models, 'wrong public smoke model')
    choices, usage = response.get('choices'), response.get('usage')
    need(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict) and
         isinstance(usage, dict), 'invalid public smoke response')
    choice = choices[0]
    message = choice.get('message')
    count, output, total = (usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
    need(isinstance(message, dict) and message.get('role') == 'assistant' and message.get('content') == PUBLIC_ANSWER and
         choice.get('finish_reason') == 'stop' and type(count) is type(output) is type(total) is int and
         0 < count < CONTEXT and 0 < output < 16 and total == count + output, 'public stock generation failed')
    return dict(model=response['model'], prompt_tokens=count, completion_tokens=output,
                finish_reason='stop', answer_sha256=guard.digest(PUBLIC_ANSWER))


def _verify_window_return(window, owner, router):
    plan, work = window.plan, window.work
    old_owner, old_router = plan['predecessor'], plan['router']
    guard.require(window.pending_unit is None, 'native trial remains bound')
    restarted = owner != old_owner
    verified = work/'verified.json'
    if os.path.lexists(verified):
        guard.require(window.restored and _sealed(verified) == dict(owner=owner, restarted=restarted, idle=True),
                      'unverified native stock return')
    else:
        # A failed admission can create comparison/ without ever stopping stock.
        guard.require(not restarted and not any(os.path.lexists(work/name) for name in
                      ('release.jsonl', 'recovery-settle.jsonl', 'restored.json')), 'unverified native stock return')
    if restarted:
        guard.require(_sealed(work/'restored.json') == owner and owner['boot'] == plan['boot'] and
                      owner['invocation'] != old_owner['invocation'], 'unverified stock restart')

    before, after = work/'router-before.json', work/'router-after.json'
    closed = os.path.lexists(work/'router-closed.json')
    if os.path.lexists(before):
        guard.require(_sealed(before) == old_router, 'unverified picker predecessor')
    if os.path.lexists(after):
        guard.require(os.path.lexists(before) and _sealed(after) == router and
                      router['invocation'] != old_router['invocation'] and (not restarted or closed),
                      'unverified picker restart')
    else:
        guard.require(not restarted and router == old_router and not closed, 'unverified picker return')


def _recover(h, isolation, operator, window, recovery, until):
    def budget():
        left = until - guard.clock()
        guard.require(left > 0, 'native smoke recovery exceeded cap')
        return left

    # Chat requires the router to obtain a shared switch lease. Keep the
    # campaign lock exclusive and reattest both owners after the request.
    with h.guard.locks():
        window.lane.check(idle=True)
        row, owner = h.admit(returning=True)
        plan = window.plan
        h.attest(row, plan['cfg'], STOCK_SHA, profile=Profile.SOLO)
        router = h._router_owner()
        _verify_window_return(window, owner, router)
        if (plan.get('track') in (guard.NATIVE_PARITY, guard.NATIVE_PREFILL) and
                os.path.lexists(recovery/'pollers-return.json')):
            # suspend() raised after restoring the collectors. Authenticate
            # handback only: this receipt cannot cover a measured interval.
            pollers = _sealed(recovery/'pollers-return.json')
            guard.require(not os.path.lexists(recovery/'pollers.json') and
                          guard._time(pollers['resumed']) and
                          until-guard.limit(plan['track']) <= pollers['resumed'] <= guard.clock(),
                          'unverified return-only polling receipt')
        else:
            pollers = _sealed(recovery/'pollers.json')
        guard.require(pollers['after'] == isolation._running(h) and
                      all(pollers['before'][key]['invocation'] != pollers['after'][key]['invocation']
                          for key in isolation.POLLERS), 'unverified polling collector return')
        h.save(recovery/'stock.json', dict(owner=owner, router=router, alias=h.ALIAS, lane='idle'))
        response = h.request(8090, '/v1/chat/completions', h.live_key(), timeout=min(30, budget()),
                             body=dict(model=h.ALIAS, messages=[dict(role='user', content=PUBLIC_PROMPT)],
                                       reasoning_effort='off', chat_template_kwargs={'enable_thinking': False},
                                       temperature=0, seed=189, max_tokens=16, cache_prompt=False))
        public = _public_result(response, (h.ALIAS, h.MODEL))
        row, current = h.admit(returning=True)
        h.attest(row, plan['cfg'], STOCK_SHA, profile=Profile.SOLO)
        guard.require(current == owner and h._router_owner() == router, 'stock or picker changed during public smoke')
        window.lane.check(idle=True)
        operator()
        budget()
        h.save(recovery/'verified.json', dict(owner=owner, router=router, alias=h.ALIAS, public=public, at=guard.clock()))


def _execute(h, run, plan):
    from deep256_campaign_window import Window, operator
    import deep256_isolation as isolation

    digest = guard.digest(plan)
    operator()
    _unchanged(plan)
    if plan['issue'] in PRESSURE_STUDIES:
        admission = native_headroom.quiet()
        _durable(run/'admission.json', admission)
        native_headroom.check_quiet(admission['start'], admission['end'])
    at = guard.clock()
    validate_plan(plan, plan, digest, at)
    attempt = dict(plan=digest, issue=plan['issue'], track=TRACK, boot=plan['boot'], at=at, seconds=guard.limit(TRACK))
    if plan['issue'] in PRESSURE_STUDIES:
        attempt['admission'] = admission
    if 'repeat' in plan:
        attempt['terminal'] = _scope_sample(h, plan['repeat']['scope'])
    recovery = run/'recovery'
    _durable(run/'attempt.json', attempt)
    recovery.mkdir(mode=0o700)
    ledger = SmokeLedger(run, attempt, plan)
    window = Window(run, plan, ledger)

    def compare(win):
        isolation.paused(h)
        h._router_closed()
        guard.require(_sealed(win.work/'router-before.json') == plan['router'], 'picker changed before native smoke')
        _unchanged(plan)
        rows = native_worker.run_worker(win, Path(plan['native_binary']), plan['argv'], plan['binary_sha256'],
                                        len(requests()))
        isolation.paused(h)
        h._router_closed()
        h.save(win.work/'native-rows.json', rows)
        validate_rows(rows, plan['tokens']['expected'])
        if 'repeat' in plan:
            panel.need(h.guard.sha(win.work/'native-worker/output.jsonl') == ORIGINAL_OUTPUT,
                       'native output changed from #189')
        return guard.digest(rows)

    failure = None
    old_handlers = {sig: signal.signal(sig, lambda *_: h.cancelled.set())
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            with isolation.suspend(h, run, recovery, track=TRACK):
                try:
                    rows_sha = window.execute(compare)
                except BaseException as exc:
                    # Let suspend record normal poller return even when local quality fails.
                    failure = exc
            if failure is not None:
                raise failure
        finally:
            # Close the counter interval before the public answer check: a
            # reconnect can invalidate its idle proof. Never skip recovery.
            try:
                if 'repeat' in plan:
                    after = _scope_sample(h, plan['repeat']['scope'])
                    h.save(recovery/'terminal.json', after)
                    guard.require(after['oom'] == attempt['terminal']['oom'], 'terminal OOM during handoff')
            finally:
                _recover(h, isolation, operator, window, recovery, at + guard.limit(TRACK))
                if plan['issue'] in PRESSURE_STUDIES:
                    final = native_headroom.final_check(admission['end'])
                    _durable(recovery/'host-final.json', final)
        if plan['issue'] in PRESSURE_STUDIES:
            panel.need(final['clean'], 'host paging or reclaim across full native handback')
        guard.require(window.restored and window.pending_unit is None and ledger.pending is None and
                      _sealed(window.work/'verified.json')['restarted'], 'missing completed native reservation')
        receipt = dict(plan_sha256=digest, journal_sha256=h.guard.sha(ledger.path), native_rows_sha256=rows_sha,
                       public_smoke_sha256=h.guard.sha(recovery/'verified.json'), native_processes=1,
                       independent_prompts=len(CASES), session_repeats=1, length_controls=1,
                       result='passed', deployment=False)
        _durable(run/'decision.json', receipt)
        return receipt
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def _sha_arg(value):
    if not re.fullmatch('[a-f0-9]{64}', value):
        raise argparse.ArgumentTypeError('expected a lowercase SHA-256 digest')
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='action', required=True)
    freeze = actions.add_parser('freeze')
    freeze.add_argument('run', type=Path)
    freeze.add_argument('--owner-sha256', type=_sha_arg, required=True)
    freeze.add_argument('--binary-sha256', type=_sha_arg, required=True)
    execute = actions.add_parser('execute')
    execute.add_argument('run', type=Path)
    execute.add_argument('--plan-sha256', type=_sha_arg, required=True)
    for action in (freeze, execute):
        action.add_argument('--after-189', type=Path, help='sealed #189 directory for either subsequent study')
        action.add_argument('--after-191', type=Path, help='sealed #191 directory for a headroom study')
        action.add_argument('--after-195', type=Path, help='unattempted #195 directory for the read-ahead study')
    freeze.add_argument('--prepare-headroom', action='store_true',
                        help='request the study-specific cache preparation on an authenticated idle host')
    args = cli.parse_args()

    os.umask(0o077)
    guard.require(not any(k.startswith(('STRATA_', 'QWEN4_')) for k in os.environ) and
                  not any(os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH',
                                                      'LD_PRELOAD', 'LD_AUDIT')),
                  'clear inherited experiment settings')
    import deep256_host as h
    import gpu_data_root
    gpu_data_root.require_shared_data_root()

    run = args.run
    freezing = args.action == 'freeze'
    issue = _study(args.after_189, args.after_191, args.after_195)
    if freezing:
        guard.require(args.prepare_headroom == (issue in PRESSURE_STUDIES), 'wrong preparation for native ticket')
    with _registration(run, h.D, freeze=freezing, issue=issue):
        path = run/'plan.json'
        if freezing:
            _freeze_requests(run)
            plan = _plan(h, run, guard.clock(), args.owner_sha256, args.binary_sha256, previous=args.after_189,
                         paging=args.after_191, pressure=args.after_195, prepare=args.prepare_headroom)
            _unchanged(plan)
            _durable(path, plan)
            print(guard.digest(plan))
        else:
            saved = _sealed(path)
            guard.require(guard.digest(saved) == args.plan_sha256 and saved['boot'] == h.rt.boot_id(),
                          'wrong native smoke plan digest or boot')
            validate_plan(saved, saved, args.plan_sha256, guard.clock())
            current = _plan(h, run, saved['at'], saved['owner_sha256'], saved['binary_sha256'],
                            previous=args.after_189, paging=args.after_191, pressure=args.after_195)
            validate_plan(saved, current, args.plan_sha256, guard.clock())
            print(json.dumps(_execute(h, run, current), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

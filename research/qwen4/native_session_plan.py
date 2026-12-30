"""One independent, private native session comparison ticket."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
from deep256_campaign_profile import Profile
from native_prefill_plan import reference
import native_prefill_result
import native_inputs
import native_session_inputs
from native_session_inputs import CACHE_MIB, NROWS
import run_native_smoke as smoke

ISSUE, TRACK = 205, guard.NATIVE_SESSION
CAP = guard.limit(TRACK)
ARM_SECONDS = 245
MINIMUM = 4 * ARM_SECONDS + 40
PARENT = '9d13b7b5ceba4ac530f433ad2c8fb03fe1f057794903a07c3fcd683ff1664d76'
HANDOFF = '8fd0fbaa280d9f9322151b7ffb6fd12d76d7ccc2be100c609a6ecfb967a3dbcd'
RECEIPTS = {
    'native-prefill.jsonl': 'debb6d279568a87df3f54ea3e6a41616adeded37b48e882c8827cb9a0ec2088e',
    'comparison/panel.json': '3eee874864a99bc9fd90f20f170ee9b2af5d4e6bb0cc3dd47c1693cd27cd2fdb',
    'comparison/paging.json': '7a8534fb503c86658c76460691c2e1e17d75987881a6cf548f1c60292022e218',
    'comparison/native-paging.json': '6862602cf70ed050c15bbbd3aea72c6b2f12af7a4920033a96518ac1f2f055d5',
    'recovery/verified.json': 'cab20bfc0b7700a5e003fea901f978e8321d82b96a5c5ed9ecbb3771dd190382',
    'recovery/host-final.json': '4df6e220ab86878d05c7ce2392c2d9f6013f81e59bc07b419e09cfc17b02cfab',
    'diagnostic.json': '96eb30e599648fd72a3a4d33fc50ecd04126324854ec1d1d6059a962d612d2eb',
}
_REQUEST_FILES = {'A': 'requests-A.json', 'B': 'requests-B.json'}
_SINGLE = {'A': _REQUEST_FILES['A']}


def _request_files(track):
    return _SINGLE if native_inputs.execution_order(track) == ('A1',) else _REQUEST_FILES


def arm_seconds(track):
    if track == guard.NATIVE_CANARY:
        return 300
    return 5500 if track == guard.NATIVE_LONG else ARM_SECONDS


def _executable(track):
    return 'infer-canary' if track == guard.NATIVE_CANARY else 'infer-engine'


def _template(run, cfg, track):
    argv = smoke.worker_args(run, cfg)
    # The canary consumes only the model paths. Its stdin is the private
    # adapter's request stream, never a path supplied by an HTTP client.
    return [*argv[:6], '--guarded'] if track == guard.NATIVE_CANARY else argv


def _minimum(track):
    # The tail retains the original admission allowance, including the absent A1.
    return arm_seconds(track) + 40 if _request_files(track) is _SINGLE else MINIMUM


@contextmanager
def _registration(run, root, *, issue, freeze, track=TRACK):
    guard.private(run, root, issue)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(list(root.glob(f'public-{issue}-????????')) == [run], 'conflicting session registration')
        expected = {_executable(track)}
        if not freeze:
            expected.update(('plan.json', *_request_files(track).values()))
        require({p.name for p in run.iterdir()} == expected, 'session ticket spent or not staged')
        yield
    finally:
        os.close(fd)


def registration(run, root, *, freeze):
    return _registration(run, root, issue=ISSUE, freeze=freeze)


class _Ledger(guard.Ledger):
    def __init__(self, run, attempt, plan, *, issue, track, validate):
        require(str(run) == plan['run'] and
                (attempt['issue'], attempt['track'], attempt['boot'], attempt['seconds']) ==
                (issue, track, plan['boot'], self.total), 'wrong session attempt')
        validate(plan, attempt['plan'], attempt['at'])
        super().__init__(run/(track+'.jsonl'), plan['boot'], [guard.initial(plan['boot'], plan['at'])])
        self.attempt = attempt
        self.prev = guard.digest(attempt)
        self._reservation = issue, track, attempt['plan']

    def reserve(self, issue, track, plan):
        at = self.attempt['at']
        require((issue, track, plan) == self._reservation and
                at <= guard.clock() < at + self.total - guard.RESERVE - _minimum(track),
                'wrong or late session reservation')
        return self._append('reserve', at, issue=issue, track=track, plan=plan, seconds=self.total)


class Ledger(_Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_counts(diagnostic, count, track):
    requests, specs = diagnostic['requests'], diagnostic['specs']
    files = _request_files(track)
    # The placement continuation still authenticates the original four-arm fixture.
    expected = ('A1',) if files is _SINGLE else native_inputs.ORDER
    require(type(requests) is dict and requests.keys() == files.keys() and
            type(specs) is dict and specs.keys() == set(expected) and
            all(type(rows) is list and len(rows) == count for rows in requests.values()) and
            all(type(spec) is dict and type(spec.get('requests')) is list and len(spec['requests']) == count
                for spec in specs.values()), 'wrong session request or specification count')


def _validate(plan, digest, now, *, issue, track, parent, count=NROWS):
    cap = guard.limit(track)
    require(guard.digest(plan) == digest and (plan['schema'], plan['issue'], plan['track'], plan['parent'],
            plan['seconds'], plan['recovery'], plan['minimum_s'], plan['arm_s']) ==
            (1, issue, track, parent, cap, guard.RESERVE, _minimum(track), arm_seconds(track)),
            'unapproved session plan or budget')
    at = plan['at']
    require(guard._time(at) and guard._time(now) and at <= now <= at + guard.LIFETIME - cap,
            'expired plan or clock rollback')
    require(plan['bindings'] == _arm_bindings(plan) and plan['argv'] == _template(Path(plan['run']), plan['cfg'], track),
            'changed session bindings or command template')
    _check_counts(plan['diagnostic'], count, track)


def validate(plan, digest, now):
    _validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def _arm_bindings(plan):
    common = {key: plan[key] for key in ('issue', 'track', 'run', 'revision', 'parent', 'boot', 'argv',
                                         'inputs', 'diagnostic', 'binary_sha256', 'program')}
    cache = 0 if plan['track'] == guard.NATIVE_CANARY else CACHE_MIB
    return {arm: guard.digest(dict(common=common, arm=arm, request_file=_REQUEST_FILES[arm[0]], cache_mib=cache))
            for arm in native_inputs.execution_order(plan['track'])}


def command(run, plan, arm):
    require(arm in native_inputs.execution_order(plan['track']) and str(run) == plan['run'] and
            plan['bindings'] == _arm_bindings(plan), 'unknown or unbound session arm')
    argv = plan['argv']
    require(argv == _template(run, plan['cfg'], plan['track']), 'changed session command template')
    for variant, name in _request_files(plan['track']).items():
        path = run/name
        binding = plan['inputs'].get(str(path))
        require(binding is not None and
                guard.digest(smoke._sealed(path)) == guard.digest(plan['diagnostic']['requests'][variant]) and
                hashlib.sha256(path.read_bytes()).hexdigest() == binding['sha'], 'session request substitution')
    if plan['track'] == guard.NATIVE_CANARY:
        return run/_executable(plan['track']), argv, plan['binary_sha256']
    selected = run/_REQUEST_FILES[arm[0]]
    return (run/'infer-engine', [*argv[:-3], '--requests-file', str(selected), '--guarded',
                                '--session-cache-mib', str(CACHE_MIB)], plan['binary_sha256'])


def _bound_predecessor(h, parent, *, issue, track, plan_sha, proof_sha, receipts):
    guard.private(parent, h.D, issue)
    previous = smoke._sealed(parent/'plan.json')
    require(guard.digest(previous) == plan_sha and previous['run'] == str(parent) and
            previous['issue'] == issue and previous['track'] == track, 'wrong native parent')
    for name, sha in receipts.items():
        guard.owned(parent/name)
        require(h.guard.sha(parent/name) == sha, 'changed native predecessor receipt')
    require(guard.digest(smoke._sealed(parent/'handback.json')) == proof_sha, 'changed native predecessor handback')
    return previous


def _predecessor(h, parent):
    previous = _bound_predecessor(h, parent, issue=203, track=guard.NATIVE_PREFILL, plan_sha=PARENT,
                                  proof_sha=HANDOFF, receipts=RECEIPTS)
    result = native_prefill_result.replay(parent, RECEIPTS['diagnostic.json'])
    require(result['plan_sha256'] == PARENT and result['proof_sha256'] == HANDOFF and
            result['outcome'] == 'mismatch' and type(result['arms']) is int and result['arms'] == 2 and
            result['difference'] == dict(left='A1', right='B1', control_request=0, request=0,
                                         position=55, field='relative_l1') and
            result['interruption'] == 'rejected' and result['restored'] is True and
            result['coding'] is None and result['timing'] is False and result['deployment'] is False and
            result['host']['swap_in_pages'] == 1 and result['host']['swap_out_pages'] == 0 and
            result['host']['clean'] is False, 'unrecognized prefill result or unverified handback')
    return previous, smoke._sealed(parent/'recovery/verified.json')


def _prepare(h, run, parent, revision, *, saved, binary_sha, issue, track, parent_sha,
             predecessor, inputs, reference, program, sources=()):
    from deep256_retry_manifest import RELEASE, RELEASE_SHA
    from deep256_campaign_window import operator
    import run_deep256_campaign as campaign

    require(type(binary_sha) is str and re.fullmatch('[0-9a-f]{64}', binary_sha) is not None and
            campaign.revision(issue, track) == revision, 'wrong session binary or controller revision')
    require(shutil.disk_usage(run).free >= 16 << 30 and h.guard.sha(RELEASE) == RELEASE_SHA and
            h.native.qwen4_strata_selected_arm(h.MODEL) == smoke.STOCK_ARM, 'disk reserve or stock drift')
    previous, returned = predecessor(h, parent)
    boot = h.rt.boot_id()
    cfg = h.control()
    require(previous['boot'] == boot == returned['owner']['boot'] and previous['cfg'] == cfg and
            previous['binary'] == smoke.STOCK_SHA, 'different host boot or serving policy')
    scope = smoke._scope_sample(h, previous['scope'])['scope']
    argv = _template(run, cfg, track)
    binary = run/_executable(track)
    guard.owned(binary, mode=0o500)
    require(os.access(binary, os.X_OK), 'session executable is not executable')
    external = {Path(path): value for path, value in previous['inputs'].items() if Path(path).parent != parent}
    require(smoke._bindings(h, external) == {str(p): v for p, v in external.items()}, 'input drift since predecessor')
    ref = reference(dict(argv=argv))
    diagnostic = inputs.make_plan(previous['diagnostic'], ref)
    _check_counts(diagnostic, inputs.NROWS, track)
    paths = {run/name: diagnostic['requests'][variant] for variant, name in _request_files(track).items()}
    if saved is not None:
        require(guard.digest(saved['diagnostic']) == guard.digest(diagnostic), 'changed session fixture')
    for path, rows in paths.items():
        if saved is None:
            smoke._durable(path, rows)
        require(guard.digest(smoke._sealed(path)) == guard.digest(rows), 'session request substitution')
    bindings = smoke._bindings(h, {binary, *paths, *sources})
    require(bindings[str(binary)]['sha'] == binary_sha, 'unapproved session executable')
    bindings.update((str(p), v) for p, v in external.items())
    inputs.preflight(diagnostic, ref, binary, binary_sha, Path(argv[1]))
    operator()
    with h.guard.locks(shared_switch=False):
        guard.Lane(h.coord, run, h.MODEL).check(idle=True)
        row, owner = h.admit()
        h.attest(row, cfg, smoke.STOCK_SHA, profile=Profile.SOLO)
        router = h._router_owner()
        require(owner == returned['owner'] and router == returned['router'], 'not the verified predecessor handback')
    plan = dict(schema=1, issue=issue, track=track, run=str(run), revision=revision, parent=parent_sha,
                at=guard.clock() if saved is None else saved['at'], boot=boot, scope=scope,
                cfg=cfg, predecessor=owner, router=router, binary=smoke.STOCK_SHA, profile=Profile.SOLO.name,
                seconds=guard.limit(track), recovery=guard.RESERVE, minimum_s=_minimum(track), arm_s=arm_seconds(track),
                argv=argv, inputs=bindings, diagnostic=diagnostic, binary_sha256=binary_sha,
                program=h.guard.sha(program))
    plan['bindings'] = _arm_bindings(plan)
    smoke._unchanged(plan)
    return plan, None, ref


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    return _prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                    issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                    inputs=native_session_inputs, reference=reference, program=Path(__file__))

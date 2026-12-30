"""One independent, single-session prefill comparison ticket."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
from deep256_campaign_profile import Profile
import native_coding
import native_inputs
import run_native_smoke as smoke

ISSUE, TRACK = 203, guard.NATIVE_PREFILL
CAP = guard.limit(TRACK)
ARM_SECONDS = 200
MINIMUM = len(native_inputs.ORDER) * ARM_SECONDS + 40
PARENT = 'd92388015bba553945af49d7f17ec6c86a8e7478117f87a407ba19a0b69c506e'
HANDOFF = 'a7bb1edebac0a1259b9f540aa6b35e509e0540d9aa39ed2add0fa09c09e02b52'
RECEIPTS = {
    'native-parity.jsonl': 'e140a0a5565f28c01580fc5c33373b775260e2756fcafa1840fbf7621c051bbc',
    'comparison/panel.json': '9d82ac3bffa2923e5b8b6b10dbb56f1a5475dc8e24eb7a2180b26a30c91a609d',
    'comparison/paging.json': '0b41778968d8ba073fbeb018dfd5f7c721a8c5c9c9a13b9fc8fd9b6f8460c251',
    'recovery/verified.json': '21ed2fb00319838212e65ee277355181bde46803f593f14a6d5e6f862e011095',
    'recovery/host-final.json': '9e5cf5d93f3b31534fb874625412093999de59d4516d5100c5caebd64d761371',
    'diagnostic.json': '256bf65311102a6ac4d4304a11802af2ae963abb0f653dffa326ee869791f86d',
}


@contextmanager
def registration(run, root, *, freeze):
    guard.private(run, root, ISSUE)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(list(root.glob(f'public-{ISSUE}-????????')) == [run], 'conflicting prefill registration')
        expected = {'infer-engine'}
        if not freeze:
            expected.update(('requests.json', 'plan.json'))
        elif os.path.lexists(run/'requests.json'):
            expected.add('requests.json')
        require({p.name for p in run.iterdir()} == expected, 'prefill ticket spent or not staged')
        yield
    finally:
        os.close(fd)


class Ledger(guard.Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        require((attempt['issue'], attempt['track'], attempt['plan'], attempt['boot'], attempt['seconds']) ==
                (ISSUE, TRACK, guard.digest(plan), plan['boot'], CAP), 'wrong prefill attempt')
        super().__init__(run/(TRACK+'.jsonl'), plan['boot'], [guard.initial(plan['boot'], plan['at'])])
        self.attempt = attempt
        self.prev = guard.digest(attempt)

    def reserve(self, issue, track, plan):
        at = self.attempt['at']
        require((issue, track, plan) == (ISSUE, TRACK, self.attempt['plan']) and
                at <= guard.clock() < at + CAP - guard.RESERVE - MINIMUM, 'wrong or late prefill reservation')
        return self._append('reserve', at, issue=issue, track=track, plan=plan, seconds=CAP)


def validate(plan, digest, now):
    require(guard.digest(plan) == digest and (plan['issue'], plan['track'], plan['seconds'], plan['recovery'],
            plan['minimum_s'], plan['arm_s']) == (ISSUE, TRACK, CAP, guard.RESERVE, MINIMUM, ARM_SECONDS),
            'unapproved prefill plan or budget')
    at = plan['at']
    require(guard._time(at) and at <= now <= at + guard.LIFETIME - CAP, 'expired plan or clock rollback')
    require(plan['bindings'] == _arm_bindings(plan), 'changed prefill bindings')


def _arm_bindings(plan):
    common = {key: plan[key] for key in ('issue', 'track', 'run', 'revision', 'parent', 'boot', 'argv',
                                         'inputs', 'diagnostic', 'binary_sha256', 'program')}
    return {arm: guard.digest(dict(common=common, arm=arm, mode='verifier' if arm[0] == 'A' else 'batched',
                                   study_file=str(Path(plan['run'])/'comparison'/arm/'study.jsonl')))
            for arm in native_inputs.ORDER}


def command(run, plan, arm):
    require(arm in native_inputs.ORDER and str(run) == plan['run'] and
            plan['bindings'] == _arm_bindings(plan), 'unknown or unbound prefill arm')
    mode = 'verifier' if arm[0] == 'A' else 'batched'
    argv = [*plan['argv'], '--prefill-mode', mode, '--study-file', str(run/'comparison'/arm/'study.jsonl'),
            '--study-id', plan['bindings'][arm]]
    return run/'infer-engine', argv, plan['binary_sha256']


def reference(plan):
    strata = Path(os.environ.get('INFER_DATA_DIR', '/dev/null'))/'qwen4-trial/strata'
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    site = str(strata/'pack-venv/lib'/version/'site-packages')
    sys.path.append(site)
    try:
        return native_coding.Reference(Path(plan['argv'][1]), strata/'repo')
    finally:
        sys.path.remove(site)


def _preflight(diagnostic, profile, ref, binary, binary_sha, pack):
    native_inputs.check_plan(diagnostic, profile, ref)
    expected = [dict(text=ref.decode(row['prompt_ids']), ids=row['prompt_ids'])
                for row in diagnostic['specs']['A1']['requests']]
    with os.fdopen(os.memfd_create('requests', os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC), 'wb') as batch:
        batch.write(json.dumps(diagnostic['requests'], allow_nan=False).encode())
        batch.flush()
        fcntl.fcntl(batch, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        native_inputs._tokenize(binary.resolve(strict=True), binary_sha, pack, batch.fileno(), expected)


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    from deep256_retry_manifest import RELEASE, RELEASE_SHA
    from deep256_campaign_window import operator
    import run_deep256_campaign as campaign

    require(type(binary_sha) is str and re.fullmatch('[0-9a-f]{64}', binary_sha) is not None and
            campaign.revision(ISSUE, TRACK) == revision, 'wrong prefill binary or controller revision')
    require(shutil.disk_usage(run).free >= 16 << 30 and h.guard.sha(RELEASE) == RELEASE_SHA and
            h.native.qwen4_strata_selected_arm(h.MODEL) == smoke.STOCK_ARM, 'disk reserve or stock drift')
    guard.private(parent, h.D, 201)
    previous = smoke._sealed(parent/'plan.json')
    require(guard.digest(previous) == PARENT and previous['run'] == str(parent) and
            previous['issue'] == 201 and previous['track'] == guard.NATIVE_PARITY, 'wrong parity parent')
    for name, sha in RECEIPTS.items():
        guard.owned(parent/name)
        require(h.guard.sha(parent/name) == sha, 'changed parity receipt')
    require(guard.digest(smoke._sealed(parent/'handback.json')) == HANDOFF, 'changed parity handback')
    returned = smoke._sealed(parent/'recovery/verified.json')
    boot = h.rt.boot_id()
    cfg = h.control()
    require(previous['boot'] == boot == returned['owner']['boot'] and previous['cfg'] == cfg and
            previous['binary'] == smoke.STOCK_SHA, 'different host boot or serving policy')
    scope = smoke._scope_sample(h, previous['scope'])['scope']
    argv = smoke.worker_args(run, cfg)
    diagnostic = previous['diagnostic']
    requests = run/'requests.json'
    if saved is None and not os.path.lexists(requests):
        smoke._durable(requests, diagnostic['requests'])
    require(guard.digest(smoke._sealed(requests)) == guard.digest(diagnostic['requests']), 'request substitution')
    binary = run/'infer-engine'
    guard.owned(binary, mode=0o500)
    require(os.access(binary, os.X_OK), 'prefill executable is not executable')
    external = {Path(path): value for path, value in previous['inputs'].items()
                if Path(path).parent != parent}
    require(smoke._bindings(h, external) == {str(p): v for p, v in external.items()}, 'input drift since parity')
    bindings = smoke._bindings(h, {requests, binary})
    require(bindings[str(binary)]['sha'] == binary_sha, 'unapproved prefill executable')
    bindings.update((str(p), v) for p, v in external.items())
    pack = Path(argv[1])
    profile = (pack/'expert-profile-40x256.bin').read_bytes()
    ref = reference(dict(argv=argv))
    _preflight(diagnostic, profile, ref, binary, binary_sha, pack)
    operator()
    with h.guard.locks(shared_switch=False):
        guard.Lane(h.coord, run, h.MODEL).check(idle=True)
        row, owner = h.admit()
        h.attest(row, cfg, smoke.STOCK_SHA, profile=Profile.SOLO)
        router = h._router_owner()
        require(owner == returned['owner'] and router == returned['router'], 'not the verified parity handback')
    plan = dict(schema=1, issue=ISSUE, track=TRACK, run=str(run), revision=revision, parent=PARENT,
                at=guard.clock() if saved is None else saved['at'], boot=boot, scope=scope,
                cfg=cfg, predecessor=owner, router=router, binary=smoke.STOCK_SHA, profile=Profile.SOLO.name,
                seconds=CAP, recovery=guard.RESERVE, minimum_s=MINIMUM, arm_s=ARM_SECONDS,
                argv=argv, inputs=bindings, diagnostic=diagnostic, binary_sha256=binary_sha,
                program=h.guard.sha(Path(__file__)))
    plan['bindings'] = _arm_bindings(plan)
    smoke._unchanged(plan)
    return plan, profile, ref

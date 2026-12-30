"""One single-session comparison, independent of every previous smoke ticket."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import sys

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
from deep256_campaign_profile import Profile
import native_coding
import native_inputs
import run_native_smoke as smoke

ISSUE, TRACK = 201, guard.NATIVE_PARITY
CAP = guard.limit(TRACK)
# 145 s process + exit/stop + 30 s drain + observation and prefix checks.
ARM_SECONDS = 200
MINIMUM = len(native_inputs.ORDER) * ARM_SECONDS + 40  # also drain the outgoing worker
IMAGES = {'reference': 'infer-reference', 'native': 'infer-diagnostic'}
ARCHIVE = '9b26ed8738bc009f5eab2ac49726adb81f18de0b727b440c22bf5ebfa5fc6c30'
PREFLIGHT = '232dcc9bb5f689301d90ff229990fe0d802e59cc72f141c24fb8e1fe390534ab'
PARENT = 'b82aa6d6505248df5744da3b1bdc0f2f76e04a0d1f569af8793d27df39047335'
HANDOFF = {
    'native-cli.jsonl': '360d7491d6fc535c749fe16bc153511aa9f65ab82b22fc3074c52fb138d4585d',
    'comparison/paging.json': '2695cdde8a26654e898ae966ee2b0fc3373e5c57f3f82481566e05fe958e1437',
    'recovery/verified.json': 'b79e2bd924ff208b47b7d5669b6d795f62e17ede8ab78595364aba9140a3652a',
    'recovery/host-final.json': 'ce718db2f04e37358a7890a6c86a5335f631cba46296695380078acb5708508e',
}


@contextmanager
def registration(run, root, *, freeze):
    guard.private(run, root, ISSUE)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A second directory cannot bypass a used ticket, including a refusal
        # between recording admission and claiming the lane.
        require(list(root.glob(f'public-{ISSUE}-????????')) == [run], 'conflicting parity registration')
        expected = {*IMAGES.values(), 'archive.json', 'preflight.json'}
        if not freeze:
            expected.update(('requests.json', 'plan.json'))
        elif os.path.lexists(run/'requests.json'):
            # A preflight interrupted before the plan was sealed may only
            # resume with the same authenticated request batch.
            expected.add('requests.json')
        require({p.name for p in run.iterdir()} == expected, 'parity ticket spent or not staged')
        yield
    finally:
        os.close(fd)


class Ledger(guard.Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        require((attempt['issue'], attempt['track'], attempt['plan'], attempt['boot'], attempt['seconds']) ==
                (ISSUE, TRACK, guard.digest(plan), plan['boot'], CAP), 'wrong parity attempt')
        super().__init__(run/(TRACK+'.jsonl'), plan['boot'], [guard.initial(plan['boot'], plan['at'])])
        self.attempt = attempt
        self.prev = guard.digest(attempt)

    def reserve(self, issue, track, plan):
        at = self.attempt['at']  # charge collector suspension and all pre-claim work
        require((issue, track, plan) == (ISSUE, TRACK, self.attempt['plan']) and
                at <= guard.clock() < at + CAP - guard.RESERVE - MINIMUM, 'wrong or late parity reservation')
        return self._append('reserve', at, issue=issue, track=track, plan=plan, seconds=CAP)


def validate(plan, digest, now):
    require(guard.digest(plan) == digest and (plan['issue'], plan['track'], plan['seconds'], plan['recovery'],
            plan['minimum_s'], plan['arm_s']) == (ISSUE, TRACK, CAP, guard.RESERVE, MINIMUM, ARM_SECONDS),
            'unapproved parity plan or budget')
    at = plan['at']
    require(guard._time(at) and at <= now <= at + guard.LIFETIME - CAP, 'expired plan or clock rollback')


def command(run, plan, arm):
    import native_boundary
    require(arm in native_inputs.ORDER, 'unknown diagnostic arm')
    spec = plan['diagnostic']['specs'][arm]
    path = run/'comparison'/arm/'boundary.jsonl'
    argv = [*plan['argv'], '--boundary-file', str(path), '--boundary-id', native_boundary.binding_id(spec)]
    return run/IMAGES['reference' if arm[0] == 'A' else 'native'], argv, spec['binary']


def _assets(h, run, previous, argv, *, freeze):
    # The private #199 inventory anchors the pair, model, input snapshot and
    # source together. Hash the snapshot before parsing any prompts or IDs.
    for name, sha in (('archive.json', ARCHIVE), ('preflight.json', PREFLIGHT)):
        guard.owned(run/name, mode=0o400)
        require(h.guard.sha(run/name) == sha, 'unrecognized #199 inputs')
    inventory = smoke._sealed(run/'archive.json')
    snapshot = smoke._sealed(run/'preflight.json')
    diagnostic = snapshot['plan']
    pack = Path(argv[1])
    images = {role: run/name for role, name in IMAGES.items()}
    for role, binary in images.items():
        guard.owned(binary, mode=0o500)
        require(os.access(binary, os.X_OK) and diagnostic['binaries'][role] ==
                inventory['executables'][binary.name]['binary'], 'diagnostic artifact identity')
    require(snapshot['digest'] == guard.digest(diagnostic) and inventory['implementation'] == diagnostic['source']
            and inventory['approved_parent_ledger_sha256'] == PARENT and inventory['preflight_sha256'] == PREFLIGHT
            and guard.digest(inventory['approved_model_inventory']) == diagnostic['model'] == inventory['model'],
            'mismatched archive, model or diagnostic')
    external = {Path(path): value for path, value in previous['inputs'].items()
                if Path(path).parent != Path(previous['run'])}
    weights = {'native': Path(argv[3]), 'ple': Path(argv[5])}
    for name, sha in inventory['approved_model_inventory'].items():
        require(external[weights.get(name, pack/name)]['sha'] == sha, 'changed model asset')
    requests = run/'requests.json'
    if freeze and not os.path.lexists(requests):
        smoke._durable(requests, diagnostic['requests'])
    require(guard.digest(smoke._sealed(requests)) == guard.digest(diagnostic['requests']), 'request substitution')
    # The predecessor pins the exact path, inode, metadata and digest for all
    # external files. Rehash at registration without displacing resident pages.
    bindings = smoke._bindings(h, {requests, *images.values(), run/'archive.json', run/'preflight.json'})
    if freeze:
        require(smoke._bindings(h, external) == {str(p): v for p, v in external.items()}, 'input drift since #197')
    bindings.update((str(p), v) for p, v in external.items())
    require(all(bindings[str(path)]['sha'] == diagnostic['binaries'][role] for role, path in images.items()),
            'unapproved diagnostic executable')
    smoke._unchanged({'inputs': bindings})
    profile = (pack/'expert-profile-40x256.bin').read_bytes()
    # Same scoped dependency as the smoke reference. Never expose a Python
    # search-path override to a transient or a recovered serving process.
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    site = str(h.S/'pack-venv/lib'/version/'site-packages')
    sys.path.append(site)
    try:
        reference = native_coding.Reference(pack, h.S/'repo')
    finally:
        sys.path.remove(site)
    native_inputs.preflight(diagnostic, profile, reference, images, pack)
    return diagnostic, bindings, profile, reference


def prepare(h, run, parent, revision, *, saved=None):
    from deep256_retry_manifest import RELEASE, RELEASE_SHA
    import run_deep256_campaign as campaign

    require(campaign.revision(ISSUE, TRACK) == revision, 'wrong parity controller revision')
    require(shutil.disk_usage(run).free >= 16 << 30 and h.guard.sha(RELEASE) == RELEASE_SHA and
            h.native.qwen4_strata_selected_arm(h.MODEL) == smoke.STOCK_ARM, 'disk reserve or stock drift')
    previous = smoke._prior(h, parent, smoke.RESERVE_ISSUE, PARENT, HANDOFF)
    returned = smoke._sealed(parent/'recovery/verified.json')
    boot = h.rt.boot_id()
    cfg = h.control()
    require(previous['boot'] == boot == returned['owner']['boot'] and previous['cfg'] == cfg and
            previous['binary'] == smoke.STOCK_SHA, 'different host boot or serving policy')
    scope = smoke._scope_sample(h, previous['repeat']['scope'])['scope']
    argv = smoke.worker_args(run, cfg)
    diagnostic, bindings, profile, reference = _assets(h, run, previous, argv, freeze=saved is None)
    with h.guard.locks(shared_switch=False):
        guard.Lane(h.coord, run, h.MODEL).check(idle=True)
        row, owner = h.admit()
        h.attest(row, cfg, smoke.STOCK_SHA, profile=Profile.SOLO)
        router = h._router_owner()
        require(owner == returned['owner'] and router == returned['router'], 'not the verified #197 handback')
    plan = dict(schema=1, issue=ISSUE, track=TRACK, run=str(run), revision=revision, parent=PARENT,
                at=guard.clock() if saved is None else saved['at'], boot=boot, scope=scope,
                cfg=cfg, predecessor=owner, router=router, binary=smoke.STOCK_SHA, profile=Profile.SOLO.name,
                seconds=CAP, recovery=guard.RESERVE, minimum_s=MINIMUM, arm_s=ARM_SECONDS,
                argv=argv, inputs=bindings, diagnostic=diagnostic)
    smoke._unchanged(plan)
    return plan, profile, reference

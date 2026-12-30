"""One fixed-history observation of the three placement splits in #221."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_first_plan as first
import native_qualify_plan as parent_ticket
import native_release_inputs as inputs
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 223, guard.NATIVE_RELEASE
BINARY_SHA = 'd6ccbf74244d008c9157b283c9bb6918c599934b0358a151fc05c1f3a3a29e7e'
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = inputs.NROWS
PARENT = 'db726bfc2e50150b56d3d46e8a8aa538e23dbd27e54de145654bad2b76b4c373'
HANDOFF = '7c2c8769f43e2711c6ed9f88afb20e37896b008d372eed9abac5430496b24e29'
RECEIPTS = {
    'native-qualify.jsonl': 'e17c5db1dc3b5ad66be5a641137ee874cb1a556d2f71bc6efa91a6a041e6d8b0',
    'comparison/panel.json': 'b374e519182120196049a7a6a54aa3d45af05822922d829e88c6885e50fc8ff4',
    'comparison/paging.json': 'acb42130ae7a2c377a0e372f8a42bed8bfe1e228ad8409142a2ab94fe5ffbe04',
    'comparison/native-paging.json': 'c88330d75f142e1773d14ace675141149683cbb55bbc77df9fe763b76d19cdb6',
    'recovery/verified.json': 'af2c65c6013503e40ee874e8ed0051ebfd3008d5ed4bae0f035793fbc6d5cb3a',
    'recovery/host-final.json': '15f972293320d551fe6fd4e48df3fe7044b4ecfc444e2655b43941caf20cf627',
    'diagnostic.json': '62888e1126ac5aafc792d6eb5b664b36a27544bb4335a69b15c83da9c522b45a',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    require(type(plan['issue']) is int and (plan['issue'], plan['track'], plan['parent']) == (ISSUE, TRACK, PARENT),
            'wrong split-point ticket or handback')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(plan['binary_sha256'] == BINARY_SHA and binding and binding['sha'] == BINARY_SHA,
            'unapproved probe worker')
    require(guard.digest(plan['diagnostic']) == inputs.PANEL_SHA, 'not the matched cold and restored split panel')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT, count=NROWS)


def command(run, plan, arm):
    _check_identity(plan)
    binary, argv, sha = first._fixed_command(run, plan, arm, ISSUE)
    return binary, [*argv, '--session-probe'], sha


def _predecessor(h, parent):
    import native_qualify_result

    previous = session._bound_predecessor(h, parent, issue=parent_ticket.ISSUE, track=parent_ticket.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    result = native_qualify_result.replay(parent, RECEIPTS['diagnostic.json'])
    require(previous['binary_sha256'] == parent_ticket.BINARY_SHA and result['plan_sha256'] == PARENT and
            result['proof_sha256'] == HANDOFF and result['outcome'] == 'mismatch' and
            result['interruption'] == 'rejected' and result['arms'] == 2 and result['restored'] is True and
            result['difference'] == dict(left='A1', right='B1', control_request=2, request=2, position=60, field='ids') and
            result['metrics_sha256'] == 'e60c2e5bda0a42315df50ec3bc6cddaccea00b19d3a62fedcb156a4e17ec4e47' and
            result['deployment'] is False and result['coding'] is None and result['timing'] is False and
            result['host']['clean'] is True and result['host']['observer_warning'] is False and
            result['host']['terminal_swap_in'] == 0, 'unverified qualification mismatch')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    guard.private(run, h.D, ISSUE)
    require(binary_sha == BINARY_SHA, 'unapproved probe worker')
    if saved is not None:
        _check_identity(saved)
    plan, profile, ref = session._prepare(
        h, run, parent, revision, saved=saved, binary_sha=binary_sha, issue=ISSUE, track=TRACK,
        parent_sha=PARENT, predecessor=_predecessor, inputs=inputs, reference=reference, program=Path(__file__))
    _check_identity(plan)
    return plan, profile, ref

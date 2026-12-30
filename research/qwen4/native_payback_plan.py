"""One independent payback panel on the authenticated repair handback."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_payback_inputs as inputs
import native_repair_plan as repair
from native_repair_plan import BINARY_SHA, reference
import native_session_plan as session

ISSUE, TRACK = 215, guard.NATIVE_PAYBACK
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = inputs.NROWS
PARENT = 'c3fa4f918f874966afcc4a6bda215fa15612e18c35d40e096f560ebdc8eec578'
HANDOFF = '0543a0c07462c06becdb0fb5b28c9591dee3173f04e8209a7187c43a9668d6b9'
_METRICS_SHA = '6dc4a0c16f02ac96b2f1d0c729d78081b798333346140e5b0caf618704bf833a'
RECEIPTS = {
    'native-repairs.jsonl': 'b1335953a4ddd5f202e21b3e9542e2b6e98ce43d1fdc8b42045127f7eaadd867',
    'comparison/panel.json': 'd91b246dde70206d32abef307fe8fa9be83612977364f34906be433de233c726',
    'comparison/paging.json': 'a9a7226cfc4ee39774e372a57de3bc9ade5261a8e0d61d5a7db1ea31dd63f7a0',
    'comparison/native-paging.json': '6d795ca9ab7350880ee143024c77bd664aaadbdb9c691f807f09f68076a4c348',
    'recovery/verified.json': '302a12925c3f2304029dd930ff34a11a7a3e109db82612c6816c2de224cdda3c',
    'recovery/host-final.json': 'ec717023488acf5db4f69db17c3347074a3532aa6eb6f8a0ffbffc0e1bd0b39b',
    'grading-start.json': '9d7a4ca732d690e30202a1bbff36ab6661948ecfe80fde8f21ce2e7e03b10d87',
    'grading.json': '3877b85ccb00e1e5e896bc9610fb48d6ff9a9d33cf0f319b5de1ae40d261868d',
    'diagnostic.json': 'd7c85601fc15183152bfabbeca7846a24dedc97149837f01c4fbe50e9f39f185',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    repair._check_ticket(plan, issue=ISSUE, track=TRACK, parent=PARENT, kind='payback')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(type(binding) is dict and binding.get('sha') == BINARY_SHA, 'unbound payback binary')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def command(run, plan, arm):
    _check_identity(plan)
    guard.private(run, run.parent, ISSUE)
    return session.command(run, plan, arm)


def _predecessor(h, parent):
    import native_repair_result

    previous = session._bound_predecessor(h, parent, issue=repair.ISSUE, track=repair.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    require(previous['binary_sha256'] == BINARY_SHA, 'wrong repair parent binary')
    result = native_repair_result.replay(parent, RECEIPTS['diagnostic.json'])
    coding = result['coding']
    # Replay validates the frozen order and distinct task identities before counting solves.
    require(repair._clean_completed(result, parent=PARENT, handoff=HANDOFF, outcome='lead') and
            result['metrics_sha256'] == _METRICS_SHA and type(coding) is list and len(coding) == 12 and
            sum(row['verified'] is True for row in coding) == 11,
            'unrecognized repair result or unverified clean handback')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved payback binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=inputs, reference=reference, program=Path(__file__))

"""One fixed-placement qualification ticket, continuing the verified #219 handback."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_first_plan as first
import native_qualify_inputs as inputs
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 221, guard.NATIVE_QUALIFY
BINARY_SHA = first.BINARY_SHA
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = inputs.NROWS
PARENT = 'a50704c992eca233d7f672945c19c5b81d616f4fa07ae7a9a017389abfc98241'
HANDOFF = '0604d11bbccbb398181fec1239171c17ee9feef1fcf3e52e56d9f5d876d84fdc'
# #213's saved-prefix requests on both sides, including all four token specs.
_PANEL_SHA = '7fbc6466fefe7de94566a03f80e0fa61023a24fa370a6f35e7214542ee9ce0ca'
RECEIPTS = {
    'native-first.jsonl': '5cc6426b472d2887b02b146e82dbea3f61568359e9a57be4efa34cd99f9b68fc',
    'comparison/panel.json': 'c6513805f5587d75690d71aff05502240c3e0731e1cf80cb69889e7cc32a29d2',
    'comparison/paging.json': 'ef91b68b3132ba81af411cef9d3394848f870c55c23a2d3bcedf4cbf9574806d',
    'comparison/native-paging.json': '9fe527de3925209f6427e8c33eaecb61dda038b5cf7028b3d631d507bd6f1cd7',
    'recovery/verified.json': '3900e740db29b26f78d9b526a31909722a0076b0b8421147677b63b307e03705',
    'recovery/host-final.json': 'aa569e39232d19d77a68dd661e5ef2cd91fcac47e9b1a1aacfe9d82efbe19147',
    'grading-start.json': '456e0327178a72e32138fe966e07004b65f416ca04aa34e2ea10069c6be30206',
    'grading.json': '4f8020b1112fe33abb8243189e649cf5cd51c4e3250559c2f6d99bca51eba42a',
    'diagnostic.json': '750f4bb6f277065c842e0ab8c438c64b87cdefdfe76aadf802639c19f82aea3c',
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
            'wrong qualification ticket or handback')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(plan['binary_sha256'] == BINARY_SHA and binding and binding['sha'] == BINARY_SHA,
            'unapproved qualification worker')
    require(guard.digest(plan['diagnostic']) == _PANEL_SHA, 'not the matched saved-prefix repair panel')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def command(run, plan, arm):
    _check_identity(plan)
    return first._fixed_command(run, plan, arm, ISSUE)


def _predecessor(h, parent):
    import native_first_result

    previous = session._bound_predecessor(h, parent, issue=first.ISSUE, track=first.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    result = native_first_result.replay(parent, RECEIPTS['diagnostic.json'])
    require(previous['binary_sha256'] == BINARY_SHA and result['plan_sha256'] == PARENT and
            result['proof_sha256'] == HANDOFF and result['outcome'] == 'lead' and
            result['interruption'] == 'completed' and result['arms'] == 4 and result['difference'] is None and
            result['restored'] is True and result['deployment'] is False and result['host']['clean'] is True and
            result['host']['observer_warning'] is False and result['host']['terminal_swap_in'] == 0 and
            result['timing']['verified'] == 3 and all(result['timing']['gates'].values()),
            'unverified first-prediction qualification candidate')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    guard.private(run, h.D, ISSUE)
    require(binary_sha == BINARY_SHA, 'unapproved qualification worker')
    if saved is not None:
        _check_identity(saved)
    plan, profile, ref = session._prepare(
        h, run, parent, revision, saved=saved, binary_sha=binary_sha, issue=ISSUE, track=TRACK,
        parent_sha=PARENT, predecessor=_predecessor, inputs=inputs, reference=reference, program=Path(__file__))
    _check_identity(plan)
    return plan, profile, ref

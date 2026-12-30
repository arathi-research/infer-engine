"""One independent repair panel on the authenticated native session handback."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_repair_inputs
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 213, guard.NATIVE_REPAIRS
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = native_repair_inputs.NROWS
PARENT = 'e708a9a1852586c435a86e1826987287f186c187f6ce42732881a99304d6ccb0'
HANDOFF = '3f4594514d3b39e21039a0f9601f5a2a7c88faffec34632b0e53123bdafe11a3'
BINARY_SHA = '3aa7bec74d72427e3ec8cb3548ccb45e34c9a340f14d9bc13f008dc102f29bfa'
RECEIPTS = {
    'native-session.jsonl': 'fce5ad75203682964d33bf11094627875aea9bdf229c5c10d17e6b9ec35bc5f9',
    'comparison/panel.json': '31f505e4f7034c8da001b8b521dfd800c5ff28f021bd1385c17e018afdee07bc',
    'comparison/paging.json': '8c71c1cdca08bdea98bb45707f36b19cb0ead0e1a6faad881300d915af637f45',
    'comparison/native-paging.json': '09fbbf323da6976d2df095f7f25e379dc15ccd292d727940f944965a3dc382ba',
    'recovery/verified.json': '49071745df36e4fcdf20528fc4429555772ff751150a6d77b35033bf2128678d',
    'recovery/host-final.json': 'a739728c750e49270a5ef0e151213fbd9f3642c5faebf091cb0d40f84f35c297',
    'diagnostic.json': '3345dc7656b41c0d17cab06a5ba877fc8bea98510426ff4a5fb32a041a3bfa9b',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_ticket(plan, *, issue, track, parent, kind):
    require(type(plan) is dict and type(plan.get('issue')) is int and
            (plan['issue'], plan.get('track'), plan.get('parent'), plan.get('binary_sha256')) ==
            (issue, track, parent, BINARY_SHA), f'unapproved {kind} ticket, parent or binary')


def _check_identity(plan):
    _check_ticket(plan, issue=ISSUE, track=TRACK, parent=PARENT, kind='repair')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def command(run, plan, arm):
    _check_identity(plan)
    guard.private(run, run.parent, ISSUE)
    return session.command(run, plan, arm)


def _clean_completed(result, *, parent, handoff, outcome):
    host = result['host']
    return (result['plan_sha256'] == parent and result['proof_sha256'] == handoff and
            result['outcome'] == outcome and type(result['arms']) is int and result['arms'] == 4 and
            result['difference'] is None and result['interruption'] == 'completed' and
            result['restored'] is True and result['deployment'] is False and
            host['clean'] is True and host['observer_warning'] is False and
            host['swap_in_pages'] == host['swap_out_pages'] == host['terminal_swap_in'] == 0)


def _predecessor(h, parent):
    import native_session_result

    previous = session._bound_predecessor(h, parent, issue=session.ISSUE, track=session.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    require(previous['binary_sha256'] == BINARY_SHA, 'wrong session parent binary')
    result = native_session_result.replay(parent, RECEIPTS['diagnostic.json'])
    coding = result['coding']
    require(_clean_completed(result, parent=PARENT, handoff=HANDOFF, outcome='equal') and
            type(coding) is dict and coding.get('verified') is True,
            'unrecognized session result or unverified clean handback')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved repair binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=native_repair_inputs, reference=reference, program=Path(__file__))

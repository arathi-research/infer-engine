"""One device-resident checkpoint panel on the rejected payback handback."""
import os
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_gdn_inputs as inputs
import native_payback_plan as payback
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 217, guard.NATIVE_GDN
BINARY_SHA = 'b95026d6bef6db804c87ee76b70618028a002b6141ba994b09cbef7ea9edc4a4'
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = inputs.NROWS
PARENT = 'ab67d02d260e99c77d224cdd03afd7e67753ca760e128904c69ea3a525b56e3b'
HANDOFF = 'd47f1e30ff5452bf1b0df45cc23e33d799489e3e436a3593f66e7e6e2e87acb6'
_METRICS_SHA = 'b57880905a1579b6d68ffeaac9117bd91140406fd8c1b7af8a0b12581e403815'
RECEIPTS = {
    'native-payback.jsonl': 'cc3908435c4f1fa427da7f998e7ed95b4226eb541b2f9524427fc434981315b2',
    'comparison/panel.json': '6433318442cafb311c6d0014dabb7b2a0c6041ab6186dbbc6856fd2da432efb4',
    'comparison/paging.json': '08e55de538506b9432a76c36ccd8b419f826db0a1fd38c8374ca4f944385f18c',
    'comparison/native-paging.json': '0590a0f96ebf1895e5e871e2ad8a50f6b4e046f7ae2df52a3d354c84c5a77780',
    'recovery/verified.json': '57bcbb8895faf8b5e632d428cbcf9ad58e70d986cec1202776a0e591d5c22382',
    'recovery/host-final.json': '81adced46028793f802dac190e5d93f99dae4312c3018337470305b6dd1e88ce',
    'diagnostic.json': 'e5f4a04b58aaad53ff295acd9afeee623af9b396a36874036b6739d5bcf96ed2',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    require(type(plan) is dict and type(plan.get('issue')) is int and
            (plan['issue'], plan.get('track'), plan.get('parent'), plan.get('binary_sha256')) ==
            (ISSUE, TRACK, PARENT, BINARY_SHA), 'unapproved GDN ticket, parent or binary')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(type(binding) is dict and binding.get('sha') == BINARY_SHA, 'unbound GDN binary')
    requests = plan['diagnostic']['requests']
    require(type(requests) is dict and requests.keys() == {'A', 'B'} and
            guard.digest(requests['A']) == guard.digest(requests['B']), 'different GDN request sets')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def command(run, plan, arm):
    _check_identity(plan)
    guard.private(run, run.parent, ISSUE)
    binary, argv, sha = session.command(run, plan, arm)
    return binary, [*argv, '--session-gdn', 'host' if arm[0] == 'A' else 'device'], sha


def _predecessor(h, parent):
    import native_payback_result

    previous = session._bound_predecessor(h, parent, issue=payback.ISSUE, track=payback.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    require(previous['binary_sha256'] == payback.BINARY_SHA, 'wrong payback parent binary')
    require(not any(os.path.lexists(parent/name) for name in ('grading-start.json', 'grading.json')),
            'unexpected payback grading')
    result = native_payback_result.replay(parent, RECEIPTS['diagnostic.json'])
    host = result['host']
    require(result['plan_sha256'] == PARENT and result['proof_sha256'] == HANDOFF and
            result['metrics_sha256'] == _METRICS_SHA and result['outcome'] == 'return_review' and
            type(result['arms']) is int and result['arms'] == 4 and result['difference'] is None and
            result['coding'] is None and result['timing'] is False and result['interruption'] == 'rejected' and
            result['restored'] is True and result['deployment'] is False and
            host['clean'] is False and host['observer_warning'] is True and
            type(host['observer_samples']) is int and host['observer_samples'] == 448 and
            type(host['swap_in_pages']) is int and host['swap_in_pages'] == 1 and
            type(host['swap_out_pages']) is int and host['swap_out_pages'] == 0 and
            type(host['terminal_swap_in']) is int and host['terminal_swap_in'] == 0,
            'unrecognized payback result or unverified handback')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved GDN binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=inputs, reference=reference, program=Path(__file__))

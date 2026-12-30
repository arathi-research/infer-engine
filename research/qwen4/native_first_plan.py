"""One fixed-inventory first-prediction panel on the authenticated GDN handback."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_first_inputs as inputs
import native_gdn_plan as gdn
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 219, guard.NATIVE_FIRST
BINARY_SHA = '06ba258e6ad2bb606f4bf226762332e6bd3cf5054a1020500184801a9f1b9f0e'
CAP = guard.limit(TRACK)
ARM_SECONDS = session.ARM_SECONDS
NROWS = inputs.NROWS
PARENT = 'e34f9fb0876d071b4d045b572f28b755648a2fb6c4aa7386ef2d73dd3cb6685b'
HANDOFF = '47e74159728097a3f6dade70e9c45fb7978fd1278a4a7d64b4f3d0ade611f198'
_METRICS_SHA = '3e5c7f5edc188d8634df95b116eaf76d0121e61713cb890f0041c5bafdf4e4c8'
RECEIPTS = {
    'native-gdn.jsonl': '2e32635fd1e6daf0c36a8625062474d5e130f689b05c4cd861d333ba68272567',
    'comparison/panel.json': '716fa33ce0241a2360ef21b45fc8042f34b5011061444b31f89031b1c61e112c',
    'comparison/paging.json': '09b9c25444c2a8f0fa10595da34119e823e48b5b6bdf02702d37c637d1508a15',
    'comparison/native-paging.json': '982e8ba2d1f18760d9bf88c9a7516e813aeffa4d214811881ea67b5ea50b5063',
    'recovery/verified.json': 'f18dd885cc0f0c5613e845fabbfa7a944f590f6d99a3b654c052a46bd259047e',
    'recovery/host-final.json': 'c0be513b94da13c51b80b274ee16ade451fcea455a5b38c80da875bca7c92a85',
    'grading-start.json': '5c402aea2c9430d8fe4fe0ba975e32a706980151d14523f36cab921c23ed84c9',
    'grading.json': '12adaa4968bf3b17a19c6df25c510b2990e9cf65559356bc3e7c0023b9f30bea',
    'diagnostic.json': '3aefe956b4ce665517a5bd3bea4653395785d33393fbb45d80534fe94eb8cd40',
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
            (ISSUE, TRACK, PARENT, BINARY_SHA), 'unapproved first ticket, parent or binary')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(type(binding) is dict and binding.get('sha') == BINARY_SHA, 'unbound first binary')
    requests = plan['diagnostic']['requests']
    require(type(requests) is dict and requests.keys() == {'A', 'B'} and
            guard.digest(requests['A']) == guard.digest(requests['B']), 'different first request sets')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT)


def command(run, plan, arm):
    _check_identity(plan)
    return _fixed_command(run, plan, arm, ISSUE)


def _fixed_command(run, plan, arm, issue):
    guard.private(run, run.parent, issue)
    binary, argv, sha = session.command(run, plan, arm)
    # Authenticate the stock command before selecting the fixed ranked prefix.
    require(argv[10] == '--expert-slots' and argv[11] == str(session.smoke.SLOTS),
            'changed first slot template')
    argv[11] = '4096' if arm[0] == 'A' else '8192'
    return binary, [*argv, '--session-gdn', 'host', '--session-first'], sha


def _predecessor(h, parent):
    import native_gdn_result
    import native_payback_oracle

    previous = session._bound_predecessor(h, parent, issue=gdn.ISSUE, track=gdn.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    require(previous['binary_sha256'] == gdn.BINARY_SHA, 'wrong GDN parent binary')
    result = native_gdn_result.replay(parent, RECEIPTS['diagnostic.json'])
    host = result['host']
    grades = result['coding']
    native_payback_oracle.validate_grade(grades)
    require(result['plan_sha256'] == PARENT and result['proof_sha256'] == HANDOFF and
            result['metrics_sha256'] == _METRICS_SHA and result['outcome'] == 'placement_lead' and
            type(result['arms']) is int and result['arms'] == 4 and result['difference'] is None and
            len(grades) == 3 and all(g['primary'] and g['holdout'] and g['verified'] for g in grades) and
            result['interruption'] == 'completed' and result['restored'] is True and
            result['deployment'] is False and host['clean'] is True and host['observer_warning'] is False and
            type(host['observer_samples']) is int and host['observer_samples'] == 402 and
            type(host['swap_in_pages']) is int and host['swap_in_pages'] == 0 and
            type(host['swap_out_pages']) is int and host['swap_out_pages'] == 0 and
            type(host['terminal_swap_in']) is int and host['terminal_swap_in'] == 0,
            'unrecognized GDN result or unverified handback')
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved first binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=inputs, reference=reference, program=Path(__file__))

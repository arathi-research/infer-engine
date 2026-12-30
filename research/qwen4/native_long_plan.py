"""One independent long-context process, conditional on both clean 4,096 controls."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_long_inputs as inputs
import native_session_plan as session
from native_session_plan import reference
import native_tail_plan as tail
import native_tail_result

ISSUE, TRACK = 224, guard.NATIVE_LONG
CAP, ARM_SECONDS, NROWS = guard.limit(TRACK), session.arm_seconds(TRACK), inputs.NROWS
BINARY_SHA = '06ba258e6ad2bb606f4bf226762332e6bd3cf5054a1020500184801a9f1b9f0e'
PARENT = '89cbb609951afbea851d35648ef5b3a038e4c4a45923fc423eeee424386f5983'
HANDOFF = 'ed00e3a4d2945141fce14e3f5f765ba08307b7bdd668b1062cd6194e79a8bc89'
RECEIPTS = {
    'native-tail.jsonl': '48bc1cf9f27c38d735c265ad26a3ed8cde7da21f5624f6155ca7e216dfe8dd96',
    'comparison/panel.json': 'd67485fd3d2d74c03f626676376687d9ad9af48ba57801512e2a80106b6f4fe6',
    'comparison/paging.json': 'd38c32a67cad0a3954e71e76b16901feaaae3e52a21e17f7a2ea3285c56a4a42',
    'comparison/native-paging.json': '175bcbfe064bb53e38838adb9e63127ff2689bac74df5b5882c5f93a384caff4',
    'recovery/verified.json': 'a9e9e5c28a7e54a578f700c220ec59316255ada8f9af59888e85b72e43dbdd58',
    'recovery/host-final.json': '80029511a065a12b7ece8278845bfc8c37a4331b3d5929b80df22a0e8ee4e768',
    'diagnostic.json': '3309480478aa4813fd52665df5ebff8d243708470d66c26b821b53043313a988',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, track=TRACK, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(type(plan['issue']) is int and (plan['issue'], plan['track'], plan['parent']) == (ISSUE, TRACK, PARENT)
            and plan['binary_sha256'] == BINARY_SHA and binding and binding['sha'] == BINARY_SHA,
            'unapproved retention ticket or executable')
    require(guard.digest(plan['diagnostic']) == inputs.PANEL_SHA, 'changed retention workload')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT, count=NROWS)


def command(run, plan, arm):
    require(arm == 'A1', 'only one retention worker authorized')
    _check_identity(plan)
    guard.private(run, run.parent, ISSUE)
    binary, argv, sha = session.command(run, plan, arm)
    require(argv[10:12] == ['--expert-slots', '4096'], 'wrong retained placement')
    return binary, [*argv, '--session-gdn', 'host'], sha


def _require_controls(result, records, events):
    # The sealed B2 warning prevents a placement result, not a check of the
    # independently observed A2. Never waive a counter in the new window.
    require(result['plan_sha256'] == PARENT and result['proof_sha256'] == HANDOFF and
            result['prefix_sha256'] == tail.PREFIX_SHA and result['interruption'] == 'rejected' and
            result['outcome'] == 'return_review' and result['restored'] is True and
            result['difference'] is None and result['deployment'] is False and result['timing'] is False and
            result['host'] == dict(clean=False, observer_samples=127, observer_warning=True,
                                   swap_in_pages=1, swap_out_pages=0, terminal_swap_in=1) and
            [row['arm'] for row in records] == list(guard.PROBE_TAIL) and len(events) == 1,
            'unrecognized control or predecessor status')
    event = events[0]
    b2, a2 = (record['proof'] for record in records[1:])
    require(event['host'] == event['terminal'] == [1, 0] and
            b2['first'] < event['start_ns']/1e9 < event['end_ns']/1e9 < b2['last'] < a2['first'],
            'predecessor event not isolated from control')


def _predecessor(h, parent):
    previous = session._bound_predecessor(h, parent, issue=tail.ISSUE, track=tail.TRACK,
                                          plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    result = native_tail_result.replay(parent, RECEIPTS['diagnostic.json'])
    records = session.smoke._sealed(parent/'comparison/panel.json')['records']
    events = session.smoke._sealed(parent/'comparison/native-paging.json')['summary']['events']
    _require_controls(result, records, events)
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved retention binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=inputs, reference=reference, program=Path(__file__))

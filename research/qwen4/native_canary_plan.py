"""One short, isolated API grant, bound to the returned retention worker and router."""
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_canary_inputs as inputs
import native_long_plan as previous
import native_long_result
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 225, guard.NATIVE_CANARY
CAP, ARM_SECONDS, NROWS = guard.limit(TRACK), session.arm_seconds(TRACK), inputs.NROWS
BINARY_SHA = 'd21dbb9a64faef65182530602e9c6022b601d4bae6bd893705998639229f5398'
PARENT = '734f5e0f92b09a9374c3e22f8953e0bb3ab62a4f14cf7ef8023060468e1529bb'
HANDOFF = 'cb0602ac1b36d28c4b1275a204e07055ced424093bf9b4a9512d7e0dcb44aab0'
RETENTION_SHA = '344ea24ea43602db180c5ee1118cdc61bc4f32c6f6e6099022c5b5938bc4489b'
RECEIPTS = {
    'native-long.jsonl': 'b44b9df35785f70b4954bc7cca6875ca4ac81b46e0845846be97043971cf4065',
    'comparison/panel.json': '2bcaea4cd41b0906516d2322bad39689bdcbc9cdccef78302dec0892f96493c5',
    'comparison/paging.json': '47488a854d23e424b1a933bb63c1ff4641a7c43c2093d7f41a4ba0dfbc91a6a6',
    'comparison/native-paging.json': 'd48b5db9e33c09df3e99ca7a5bbe1bc4ca33b7809bbe1c170042b9b418c210f4',
    'recovery/verified.json': '367f9ac81e4ded525438f98d30b3cfc9fe5652ecec4d17dfaf5ec640d8a87b31',
    'recovery/host-final.json': '4fb07fe9f92931c29fb341de6535458cf9c96ca070838774d1a2a5eba7a5df81',
    'diagnostic.json': 'c0b2975dbd18a53d3e259434e50a5801a5a59d9522c41845c78b7a6b261883ad',
}


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, track=TRACK, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-canary'))
    require(type(plan['issue']) is int and (plan['issue'], plan['track'], plan['parent']) == (ISSUE, TRACK, PARENT)
            and plan['binary_sha256'] == BINARY_SHA and binding and binding['sha'] == BINARY_SHA,
            'unapproved canary ticket or executable')
    require(guard.digest(plan['diagnostic']) == inputs.PANEL_SHA, 'changed canary workload')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT, count=NROWS)


def command(run, plan, arm):
    require(arm == 'A1', 'only one canary worker authorized')
    _check_identity(plan)
    guard.private(run, run.parent, ISSUE)
    return session.command(run, plan, arm)


def _predecessor(h, parent):
    plan = session._bound_predecessor(h, parent, issue=previous.ISSUE, track=previous.TRACK,
                                      plan_sha=PARENT, proof_sha=HANDOFF, receipts=RECEIPTS)
    result = native_long_result.replay(parent, RECEIPTS['diagnostic.json'])
    require(result['plan_sha256'] == PARENT and result['proof_sha256'] == HANDOFF and
            result['arms'] == 1 and result['restored'] is True and result['deployment'] is False and
            result['timing'] is False and result['coding'] is None and
            guard.digest(result) == RETENTION_SHA, 'unrecognized long-context evidence or handback')
    return plan, session.smoke._sealed(parent/'recovery/verified.json')


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    require(binary_sha == BINARY_SHA, 'unapproved canary binary')
    guard.private(run, h.D, ISSUE)
    if saved is not None:
        _check_identity(saved)
    return session._prepare(h, run, parent, revision, saved=saved, binary_sha=binary_sha,
                            issue=ISSUE, track=TRACK, parent_sha=PARENT, predecessor=_predecessor,
                            inputs=inputs, reference=reference, program=Path(__file__), sources=inputs.SOURCES)

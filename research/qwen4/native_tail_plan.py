"""One missing suffix, conditional on the original rejected control; never repeat A1."""
from pathlib import Path
import sys

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_first_plan as first
import native_release_inputs as inputs
from native_release_inputs import preflight
import native_release_plan as original
import native_release_prefix as prefix
import native_session_plan as session
from native_session_plan import reference

ISSUE, TRACK = 227, guard.NATIVE_TAIL
BINARY_SHA = original.BINARY_SHA
CAP = guard.limit(TRACK)
ARM_SECONDS, NROWS = original.ARM_SECONDS, inputs.NROWS
PARENT = prefix.PLAN
PREFIX_SHA = 'bc450d38d617238e7a9dd24e832d568e05c7351f8bd51ba345e500d1bcff742d'


def registration(run, root, *, freeze):
    return session._registration(run, root, issue=ISSUE, freeze=freeze)


class Ledger(session._Ledger):
    total, caps = CAP, {TRACK: CAP}

    def __init__(self, run, attempt, plan):
        guard.private(run, run.parent, ISSUE)
        super().__init__(run, attempt, plan, issue=ISSUE, track=TRACK, validate=validate)


def _check_identity(plan):
    require(type(plan['issue']) is int and (plan['issue'], plan['track'], plan['parent']) == (ISSUE, TRACK, PARENT),
            'wrong continuation ticket')
    binding = plan['inputs'].get(str(Path(plan['run'])/'infer-engine'))
    require(plan['binary_sha256'] == BINARY_SHA and binding and binding['sha'] == BINARY_SHA,
            'unapproved probe worker')
    require(plan['prefix_sha256'] == PREFIX_SHA and guard.digest(plan['diagnostic']) == inputs.PANEL_SHA,
            'changed control or split points')


def validate(plan, digest, now):
    _check_identity(plan)
    session._validate(plan, digest, now, issue=ISSUE, track=TRACK, parent=PARENT, count=NROWS)


def command(run, plan, arm):
    require(arm in guard.PROBE_TAIL, 'cannot repeat the original control')
    _check_identity(plan)
    binary, argv, sha = first._fixed_command(run, plan, arm, ISSUE)
    return binary, [*argv, '--session-probe'], sha


def control(parent):
    review, previous, record, bundle = prefix.review(parent)
    require(guard.digest(review) == PREFIX_SHA, 'changed rejected control or recovery')
    return previous, record, bundle


def _predecessor(h, parent):
    guard.private(parent, h.D, original.ISSUE)
    previous, _, _ = control(parent)
    return previous, session.smoke._sealed(parent/'recovery/verified.json')


def make_plan(previous, ref):
    inputs.check_plan(previous, ref)
    return previous


def prepare(h, run, parent, revision, *, saved=None, binary_sha):
    guard.private(run, h.D, ISSUE)
    require(binary_sha == BINARY_SHA, 'unapproved probe worker')
    if saved is not None:
        _check_identity(saved)
    plan, profile, ref = session._prepare(
        h, run, parent, revision, saved=saved, binary_sha=binary_sha, issue=ISSUE, track=TRACK,
        parent_sha=PARENT, predecessor=_predecessor, inputs=sys.modules[__name__], reference=reference,
        program=Path(__file__))
    plan.update(source=str(parent), prefix_sha256=PREFIX_SHA)
    _check_identity(plan)
    return plan, profile, ref

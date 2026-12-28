"""Authenticate the stopped #80 probe and the completed #84 projection handback."""
import hashlib
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_campaign_guard import require
from deep256_panel import HERE, _local

_local('picker_paging', HERE.parents[1]/'scripts')
import deep256_campaign_handoff as handoff

JOURNAL = '2664677c1f4bd28f413a6d0516b84ba2a66c19f13f98ed1de3b6a31468cde3d8'
PLAN = 'c610e6c1c8fc73f4450a0a89589368bba5514d7c668ea0169a4e1f6914cd8619'
STOPPED = '056bc29d17225529423eac359e4a856eafc53b3c9eb25d3e87c585feff30fc18'
OPERATIONAL = 'eb3be671940502d2b1ad148bf7c5a3699c8300f49ac931ccfa54eb867d1fe635'
PARITY_SHA256 = '02b1d0b201295313c1056cc70f16b03a2c38e3bc977bb4dfd46f2e26c0b61887'
EVENTS_SHA256 = '563092a849439cde6b61f5e7fb024134da933d388f60db460e7f4ba33346e4f9'
COMPLETED = '46ca8bf82e422cfba243ae026f3ab5fb3c01e334abb702874600ea3a97e2eec6'
EVIDENCE = '26479acacc48cfed8611f189906beb98f5d1f5cb4739e4f32ca6368b5744792f'


def _pinned(path, sha, mode=0o400):
    guard.owned(path, mode=mode)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha, 'different published projection input')
    return raw


def _original_run(root, receipt):
    require(type(receipt) is dict and type(receipt.get('run')) is str and
         down._exact([receipt.get('issue'), receipt.get('track')], [80, guard.SCALE]),
         'wrong original scale ticket')
    run = Path(receipt['run'])
    require(str(run) == receipt['run'], 'noncanonical original scale directory')
    guard.private(run, root, 80)
    return run


def _stopped(result):
    require(down._exact(result, dict(outcome='blocked', handback_verified=False,
         parity=True, timing_admissible=False, evidence_sha256=STOPPED, journal_sha256=JOURNAL,
         plan_sha256=PLAN, shapes=[dict(n=n, copies=c, triplets=36, graph_calls=13824)
                                  for n, c in ((512, 8), (8192, 1))])),
         'different stopped scale evidence')


def _operational(receipt, terminal, before, router):
    boot = terminal['boot']
    require(terminal['outcome'] == 'unsafe' and terminal['restored'] is False,
         'original scale journal was not stopped')
    owner = handoff._owner(receipt['owner'], boot)
    observed, lane = receipt['observed'], receipt['original_lane_sha256']
    # The pinned receipt commits to the picker warmup terminal and released lane,
    # neither of which should be looked up through mutable live state.
    warmup = receipt['terminal_sha256']
    require(down._exact(receipt, dict(event='operational-return', plan=PLAN, journal=JOURNAL,
            terminal_sha256=warmup, owner=owner, router=router,
            original_lane_sha256=lane, observed=observed, timing_admissible=False,
            original_outcome='unsafe', services=7, deployment=False)) and
            all(type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha) for sha in (warmup, lane)) and
            guard._time(observed) and observed > terminal['at'] and
            before['boot'] == boot and owner['unit'] == before['unit'] and owner['group'] == before['group'] and
            owner['invocation'] != before['invocation'], 'unbound operational return after scale stop')
    return owner


def original(root):
    ticket = root/'public-80-scale-bench.ticket'
    guard.owned(ticket, mode=0o400)
    return ticket, _original_run(root, down._json(ticket.read_bytes()))


def prior(root: Path) -> tuple[dict, set[Path]]:
    """Authenticate the spent attempt and return its later owner, not a timing decision."""
    from deep256_campaign_scale import audit_stop

    ticket, run = original(root)
    _stopped(audit_stop(run, JOURNAL))

    operational = run/'operational-return.json'
    journal = run/'scale-bench.jsonl'
    parity = run/'comparison/parity.jsonl'
    events = run/'comparison/events.jsonl'
    _, terminal = map(down._json, _pinned(journal, JOURNAL, 0o600).splitlines())
    _pinned(parity, PARITY_SHA256)
    _pinned(events, EVENTS_SHA256)
    evidence = handoff._Evidence(run)
    owner = _operational(down._json(_pinned(operational, OPERATIONAL)), terminal,
                         evidence.sealed('comparison/before.json'),
                         evidence.sealed('comparison/router-after.json'))
    return owner, {ticket, operational, journal, parity, events, run/'plan.json'}


def completed(root, *, full=False):
    """Replay before admission; recheck the sealed predecessor at each arm."""
    ticket = root/'public-84-scale-bench.ticket'
    prior = down._json(_pinned(ticket, 'e33e1fc9a1fe89df810d07ff8a389f0011317e4080c059f4f5e679998af5c080'))
    run = Path(prior['run'])
    guard.private(run, root, 84)
    journal, verified = run/'scale-bench.jsonl', run/'comparison/verified.json'
    _pinned(journal, COMPLETED, 0o600)
    receipt = down._json(_pinned(verified, '8ddd38f6874e202bef42d65c723688375c7b8dfeb28e2c879c802d9345e26a35'))
    owner = handoff._owner(receipt['owner'], prior['boot'])
    if full:
        from deep256_campaign_scale import replay
        result = replay(run, COMPLETED)
        require(result['evidence_sha256'] == EVIDENCE and result['result']['selection'] == 'stock'
                and result['deployment'] is False, 'unverified #84 decision')
    return owner, {ticket, journal, verified, run/'plan.json', run/'decision.json'}

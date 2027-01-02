"""Keep client traffic off the measured interval without relaxing the socket veto."""
from contextlib import contextmanager
import json
import secrets

import deep256_campaign_guard as guard
from deep256_matrix_shapes import write
from deep256_panel import HERE, _local, need

_local('picker_paging', HERE.parents[1]/'scripts')
import deep256_campaign_handoff as handoff

POLLERS = ('strata-observe-exporter.service', 'strata-observe-history.service')
POOL_TICKET = 'public-83-pool-isolated.ticket'


def _running(h):
    from deep256_paced_study import observers
    bindings = observers(h)  # checks the installed code, executable, arguments and cgroups
    return {name: bindings[name][2] for name in POLLERS}


def paused(h):
    for unit in h.guard.units(*POLLERS).values():
        need(unit['LoadState'] == 'loaded' and unit['ActiveState'] == 'inactive' and unit['SubState'] == 'dead'
             and unit['MainPID'] == '0' and not unit['ControlGroup'], 'polling collector not stopped')


def _fallback(track):
    # Allow two minutes beyond the full reservation, including restoration.
    if track in (*guard.NATIVE_COMPARISONS, guard.GLIMMER_CUDA):
        return guard.limit(track) // 60 + 2
    if track in (guard.HARD, guard.ARENA, *guard.RECLAIM_TRACKS):
        return 17
    return 15 if track in (guard.ENGINE, guard.REVISION) else 9


@contextmanager
def suspend(h, run, work, *, track=None):
    """Stop only the two known scrapers. Arm recovery before stopping either one."""
    timer = 'deep256-resume-'+secrets.token_hex(10)+'.timer'
    armed = restoring = False
    start = end = None
    try:
        with h.guard.locks(shared_switch=False):
            guard.Lane(h.coord, run, h.MODEL).check(idle=True)
            h.selected(h.status())
            h.rt.local_idle(h.MODEL)
            before = _running(h)
            h.rt.command(['/usr/bin/systemd-run', '--user', '--quiet', '--collect', '--unit='+timer.removesuffix('.timer'),
                          f'--on-active={_fallback(track)}min', '--timer-property=AccuracySec=1s',
                          '/usr/bin/systemctl', '--user', 'start', *POLLERS], timeout=15)
            armed = True
            unit = h.rt.unit_info(timer)
            need(unit['ActiveState'] == 'active' and unit['SubState'] == 'waiting', 'no collector fallback')
            for name in POLLERS:
                h.same_owner(h.rt.unit_info(name), before[name])
            restoring = True
            h.rt.systemctl('stop', *POLLERS, timeout=30)
            paused(h)
            start = guard.clock()
        yield
        paused(h)
        end = guard.clock()
    finally:
        if restoring:
            h.rt.systemctl('start', *POLLERS, timeout=30)
            after = _running(h)
        if armed:
            # Leave the fallback armed if restoration could not be established.
            h.rt.systemctl('stop', timer, timeout=15)
            need(h.rt.unit_info(timer)['ActiveState'] == 'inactive', 'collector timer still armed')
        if (track in (guard.REVISION, guard.HARD, guard.ARENA, guard.GLIMMER_CUDA,
                      *guard.NATIVE_COMPARISONS, *guard.RECLAIM_TRACKS) and
                start is not None and end is None and work.is_dir()):
            # A rejected window still needs evidence of recovery. Do not
            # create a success interval or let this substitute for pollers.json.
            h.save(work/'pollers-return.json', dict(before=before, after=after, resumed=guard.clock()))
    need(all(before[k]['invocation'] != after[k]['invocation'] for k in POLLERS), 'collector generation unchanged')
    h.save(work/'pollers.json', dict(before=before, after=after, start=start, end=end))


def verify_pollers(evidence, prefix, start, end, *, track=None):
    proof = evidence.sealed(prefix+'pollers.json')
    need(guard._time(proof['start']) and guard._time(proof['end']) and proof['start'] <= start < end <= proof['end']
         and proof['end']-proof['start'] < 60*_fallback(track), 'uncovered benchmark interval')
    for name in POLLERS:
        before, after = (handoff._owner(proof[k][name]) for k in ('before', 'after'))
        need(before['unit'] == after['unit'] == name and before['group'] == after['group'] and
             before['invocation'] != after['invocation'], 'unverified polling collector return')


@contextmanager
def pool_window(h, stage, build, owner):
    """One CPU attempt, same resident model, public listener closed only during the probe."""
    run = stage.parent
    guard.private(run, h.D, 83)
    h.hr.assert_switch_lease(h.rt, retained=True)
    paused(h)
    ticket = dict(run=str(run), owner=owner, build=build, at=guard.clock())
    write(h.D/POOL_TICKET, (json.dumps(ticket, sort_keys=True)+'\n').encode())
    with h._private_router(stage):
        h._router_closed()
        yield
        h._router_closed()
        paused(h)
    need(h._router_owner() == h.guard.load(stage/'router-after.json'), 'router ownership drift')


def pool_proof(stage, build):
    run = stage.parent
    evidence = handoff._Evidence(run.parent)
    ticket = evidence.sealed(POOL_TICKET)
    prefix = f'{run.name}/{stage.name}/'
    owner = handoff._owner(ticket['owner'])
    returned = evidence.sealed(prefix+'pool-return.json')
    before, after = (handoff._owner(evidence.sealed(prefix+'router-'+k+'.json')) for k in ('before', 'after'))
    closed = evidence.sealed(prefix+'router-closed.json')
    need(ticket['run'] == str(run) and ticket['build'] == build and returned['owner'] == owner and
         guard._time(ticket['at']) and guard._time(returned['at']) and returned['at']-ticket['at'] <= 180 and
         guard._time(closed['at']) and before['unit'] == after['unit'] == 'infer-context-router.service' and
         before['group'] == after['group'] and before['invocation'] != after['invocation'],
         'unverified isolated CPU handback')
    verify_pollers(evidence, prefix, ticket['at'], returned['at'])
    return guard.digest(evidence.files)

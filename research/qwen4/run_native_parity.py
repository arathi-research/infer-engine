#!/usr/bin/env python3
"""Freeze or spend one registered native parity ticket. Never change a preset."""
import argparse
import json
import os
from pathlib import Path
import signal

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import deep256_isolation as isolation
import deep256_panel as panel
import native_capture
import native_comparison
import native_headroom
import native_inputs
import native_parity_plan as ticket
import native_parity_result as evidence
import native_worker
import run_native_smoke as smoke


def _panel(h, win, profile, reference, records):
    plan, run = win.plan, win.run
    require(smoke._sealed(win.work/'router-before.json') == plan['router'], 'picker changed before parity')
    bundles = {}
    for i, arm in enumerate(native_inputs.ORDER):
        win.budget((len(native_inputs.ORDER)-i) * ticket.ARM_SECONDS)
        isolation.paused(h)
        h._router_closed()
        smoke._unchanged(plan)
        binary, argv, digest = ticket.command(run, plan, arm)
        print(f'{arm}: starting isolated worker', flush=True)
        native_worker.run_worker(win, binary, argv, digest, 5, arm=arm)
        require(win.pending_unit is None, 'incomplete parity drain')
        isolation.paused(h)
        h._router_closed()
        smoke._unchanged(plan)
        try:
            seals = native_capture.seal(win.work/arm)
        except ValueError as exc:
            # Missing diagnostic output after a proven drain is not a host incident.
            raise panel.Invalid('invalid native capture: '+arm) from exc
        record, bundle = evidence.arm_proof(run, plan, arm, records, seals)
        smoke._durable(win.work/arm/'capture.json', record)
        records.append(record)
        bundles[arm] = bundle
        win.budget()
        try:
            difference = native_comparison.check_prefix(plan['diagnostic'], evidence.trust(plan, records),
                                                        bundles, profile=profile, reference=reference)
        except ValueError as exc:
            raise panel.Invalid('invalid native evidence or quality control: '+arm) from exc
        if difference:
            return difference['difference']
        print(f'{arm}: exit, drain, input history, routes, head and controls verified', flush=True)
    return None


def _isolated(h, win, operator, profile, reference, attempt):
    run = win.run
    recovery = run/'recovery'
    recovery.mkdir(mode=0o700)
    result = dict(records=[], difference=None)
    finished = False

    def compare(window):
        nonlocal finished
        result['difference'] = _panel(h, window, profile, reference, result['records'])
        smoke._durable(window.work/'panel.json', result)
        finished = True
        panel.need(result['difference'] is None, 'first native boundary disagreement')

    failure = None
    entered = False
    old = {sig: signal.signal(sig, lambda *_: h.cancelled.set())
           for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            with isolation.suspend(h, run, recovery, track=ticket.TRACK):
                entered = True
                try:
                    win.execute(compare)
                except BaseException as exc:
                    # Even a failed comparison must exit the scraper bracket
                    # normally so the restored generations can be authenticated.
                    failure = exc
        finally:
            try:
                terminal = smoke._scope_sample(h, win.plan['scope'])
                smoke._durable(recovery/'terminal.json', terminal)
                require(terminal['oom'] == attempt['terminal']['oom'], 'coordinator OOM')
            finally:
                try:
                    # A refusal before either collector was touched must not
                    # send a smoke request to the busy public worker.
                    if entered or os.path.lexists(recovery/'pollers-return.json'):
                        smoke._recover(h, isolation, operator, win, recovery, attempt['at']+ticket.CAP)
                        print('Original public answer, stock worker, router, pollers and idle lane verified', flush=True)
                finally:
                    final = native_headroom.final_check(attempt['admission']['end'])
                    smoke._durable(recovery/'host-final.json', final)
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)
    if failure is not None:
        # Only a substantiated difference or a nonfatal final host warning
        # has a replayable result. Admission, deadlines and drift never do.
        if not (finished and isinstance(failure, panel.Invalid) and
                (result['difference'] or smoke._sealed(win.work/'paging.json')['warning'])):
            raise failure
    require(finished and win.restored and win.pending_unit is None and win.ledger.pending is None
            and not win.unsafe and not h.cancelled.is_set(), 'incomplete parity or handback')
    return result


def execute(h, run, plan, profile, reference):
    from deep256_campaign_window import Window, operator

    operator()
    smoke._unchanged(plan)
    digest = guard.digest(plan)
    # A cancelled or failed observation must not give us another draw.
    smoke._durable(run/'admission-start.json', dict(at=guard.clock(), plan=digest, boot=plan['boot']))
    admission = native_headroom.quiet()
    smoke._durable(run/'admission.json', admission)
    native_headroom.check_quiet(admission['start'], admission['end'])
    at = guard.clock()
    ticket.validate(plan, digest, at)
    attempt = dict(plan=digest, issue=ticket.ISSUE, track=ticket.TRACK, boot=plan['boot'], at=at,
                   seconds=ticket.CAP, admission=admission, terminal=smoke._scope_sample(h, plan['scope']))
    smoke._durable(run/'attempt.json', attempt)
    window = Window(run, plan, ticket.Ledger(run, attempt, plan))
    captured = _isolated(h, window, operator, profile, reference, attempt)
    # No project execution or scoring while production is displaced.
    smoke._unchanged(plan)
    proof = evidence.handback(run, plan, captured, attempt)
    smoke._durable(run/'handback.json', proof)
    verdict = evidence.replay(run, plan, captured, profile, reference)
    decision = dict(plan_sha256=digest, proof_sha256=guard.digest(proof), arms=len(captured['records']),
                    interruption=proof['ledger'], restored=proof['restored'], host=proof['host'], **verdict)
    smoke._durable(run/'diagnostic.json', decision)
    return decision


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest='action', required=True)
    for action in ('freeze', 'execute'):
        command = mode.add_parser(action)
        command.add_argument('--run', type=Path, required=True)
        command.add_argument('--after-197', type=Path, required=True)
        command.add_argument('--revision', required=True)
        if action == 'execute':
            command.add_argument('--plan-sha256', type=smoke._sha_arg, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    require(not any(k.startswith(('STRATA_', 'QWEN4_')) for k in os.environ) and
            not any(os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH',
                                                'LD_PRELOAD', 'LD_AUDIT')), 'clear inherited experiment settings')
    import deep256_host as h
    import gpu_data_root
    gpu_data_root.require_shared_data_root()
    freeze = args.action == 'freeze'
    with ticket.registration(args.run, h.D, freeze=freeze):
        path = args.run/'plan.json'
        saved = None if freeze else smoke._sealed(path)
        if not freeze:
            ticket.validate(saved, args.plan_sha256, guard.clock())
            require(saved['boot'] == h.rt.boot_id(), 'boot changed')
        plan, profile, reference = ticket.prepare(h, args.run, args.after_197, args.revision, saved=saved)
        if freeze:
            smoke._durable(path, plan)
            print(guard.digest(plan))
        else:
            ticket.validate(plan, args.plan_sha256, guard.clock())
            print(json.dumps(execute(h, args.run, plan, profile, reference), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

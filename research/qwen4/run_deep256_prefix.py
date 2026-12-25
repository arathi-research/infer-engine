#!/usr/bin/env python3
"""Adaptive solo prefix screens. No configuration edits or release path."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import signal

import deep256_host as h
from deep256_host import guard, need, now, record, save
import deep256_panel as panel
import deep256_prefix as prefix
import deep256_prefix_gate as gate
import deep256_prefix_repairs as workload
import deep256_prefix_tail as tail
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_retry_manifest as pins
import deep256_traces as traces
import run_deep256 as runner
import run_deep256_repeat as prior
from run_deep256_repairs import budget

SECONDS = 1200
RECOVERY = 180


def freeze(epoch):
    # Reuse the sealed metrics-release asset and graded fixture bindings, not
    # the deterministic diagnostic override from the history experiment.
    parent_dir = prior.parent_path()
    path = parent_dir/'plan.json'
    need(guard.sha(path) == prior.INPUTS['plan.json'], 'repair plan drift')
    old = guard.load(path)
    for name, sha in old['sources'].items():
        need(guard.sha(h.R/name) == sha, 'source drift: ' + name)
    parent, fixtures = runner.frozen(parent_dir, panel)
    need(runner.digest(parent) == old['parent'] and h.rt.picker_authority(h.MODEL) == h.OLD, 'parent drift')
    cfg = parent['cfg']
    need(guard.sha(Path(cfg['exe'])) == old['binary'] and not cfg['extra_env']
         and not cfg['auto_strata_prefix'] and cfg['parallel'] == 1, 'not the adaptive solo control')
    # The monitoring merge brought the *checkout* up to the already sealed
    # picker. Bind both file versions; every extracted function and case must
    # still match the original repair receipt byte for byte.
    need(guard.sha(pins.RELEASE) == pins.RELEASE_SHA, 'release drift')
    binding = guard.load(pins.RELEASE)['files']['picker_local_native.py']
    expected = old['repairs']
    task, = [t for t in expected['tasks'] if t['name'] == 'system-prefix']
    need(task['source_sha256'] == binding['before_sha256'] and
         guard.sha(h.APP/task['source']) == binding['sha256'], 'wrong metrics predecessor or live source')
    task['source_sha256'] = binding['sha256']
    need(repairs.preflight(expanded=True) == expected, 'repair controls changed')
    paths = [Path(__file__), *(Path(m.__file__) for m in (prefix, gate, workload, prior, tail))]
    audit_plan = {}
    if epoch in ('epoch43', 'epoch45', 'epoch47', 'epoch49', 'epoch51', 'epoch53', 'epoch55'):
        import deep256_prefix_audit as audit
        paths.extend(Path(m.__file__) for m in (audit, audit.hidden, audit.transfer))
        audit_plan = dict(controls=audit.preflight())
        if epoch in ('epoch51', 'epoch53', 'epoch55'):
            import deep256_fixed_trace as fixed
            if epoch in ('epoch53', 'epoch55'):
                audit_plan['expert_slots'] = 9000
            if epoch == 'epoch55':
                need('--eos-ids' not in cfg['args'], 'unexpected EOS override')
                audit_plan['terminal_eos'] = list(fixed.EOS)
            paths.extend(Path(m.__file__) for m in (fixed, fixed.history, fixed.split, fixed.repeat))
            audit_plan.update(repeats=fixed.N, prompt=fixed.PROMPT, lookup=[True, False, True])
        elif epoch == 'epoch43':
            audit_plan['history'] = audit.history()
        else:
            import deep256_local_edit as edit
            paths.append(Path(edit.__file__))
            audit_plan['names'] = dict(repairs=[t['name'] for t in expected['tasks']],
                                       transfer=list(audit.suites()[1]))
            if epoch in ('epoch47', 'epoch49'):
                import deep256_shared_writer as shared
                paths.append(Path(shared.__file__))
                audit_plan['sweeps'] = list(shared.ORDER if epoch == 'epoch47' else shared.EXAMPLE_ORDER)
            if epoch == 'epoch49':
                import deep256_contract_examples as examples
                paths.append(Path(examples.__file__))
                audit_plan['public'] = examples.preflight()
    branches = {name: fixtures.measure(body) for name, body, _ in prefix.branches(fixtures)}
    plan = dict(epoch=epoch, tail_chars=0 if epoch == 'epoch28' else tail.TAIL_CHARS,
                previous=prior.INPUTS['plan.json'], repairs=expected, release=pins.RELEASE_SHA,
                binary=old['binary'], cfg=cfg, fixtures=fixtures.digest,
                seconds=SECONDS, recovery=RECOVERY, seed=panel.panel.SEED, order=list(prior.ORDER),
                sources={path.name: guard.sha(path) for path in paths}, branches=branches, **audit_plan)
    return plan, fixtures


def measure(run, work, name, plan, fixtures, deadline):
    budget(deadline)
    arm = work/name
    arm.mkdir()
    pin = name == 'B' or plan['epoch'] in ('epoch45', 'epoch47', 'epoch49')
    cfg = plan['cfg']
    save(arm/'config.json', dict(cfg=cfg, pin=pin, fixtures=fixtures.digest))
    h.coord.set_gpu_state('running', name, run.name, 'deep256')
    record(run, 'launch', arm=name)
    with h.private_trial(arm, cfg, plan['binary']) as (mon, key, startup):
        save(arm/'warmup.json', dict(startup_s=startup, warmup_s=runner.warm(mon, key)))

        def chat(body):
            budget(deadline)
            need(mon.paging.peak == 0, 'observed paging')
            row = mon.chat(key, tail.reserve_tail(body) if pin and plan['tail_chars'] else body)
            runner.append_sample(arm, row)
            return row

        if pin and plan['epoch'] in ('epoch41', 'epoch43', 'epoch45', 'epoch47', 'epoch49'):
            result = tail.scoped_screen(chat, fixtures)
        else:
            result = prefix.screen(chat, fixtures, pin=pin)
        save(arm/'siblings.json', result)
        record(run, 'siblings', arm=name)
        if plan['epoch'] in ('epoch47', 'epoch49'):
            import deep256_shared_writer as shared
            result.update(shared.measure(chat, fixtures, **_retry_options(plan['epoch'])))
        elif plan['epoch'] in ('epoch43', 'epoch45'):
            import deep256_prefix_audit as audit
            repair = prod.repair
            if plan['epoch'] == 'epoch45' and name == 'B':
                import deep256_local_edit as edit
                repair = edit.repair
            result.update(audit.measure(chat, fixtures, pin, repair=repair))
        else:
            result['repairs'] = workload.workload(chat, fixtures, repairs.tasks(expanded=True),
                                                  partial(repairs.grade, expanded=True), pin=pin)
        budget(deadline)
    need(traces.released(arm), 'missing release evidence')
    result = runner.safe_result(result, mon, startup)
    save(arm/'result.json', result)
    need(result['safety_ok'] and mon.paging.peak == 0, 'unsafe trial')
    record(run, 'measured', arm=name, summary=result['repairs']['summary'])
    return result


def _retry_options(epoch):
    if epoch == 'epoch49':
        import deep256_contract_examples as examples
        return dict(examples=examples.EXAMPLES, transfer_hidden=examples.route_holdouts())
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true', help='take exclusive GPU lease for the frozen screen')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    epoch, sep, suffix = run.name.partition('-')
    need(run == run.resolve(strict=True) and run.parent == h.D
         and epoch in ('epoch28', 'epoch39', 'epoch41', 'epoch43', 'epoch45', 'epoch47', 'epoch49', 'epoch51', 'epoch53', 'epoch55')
         and sep and len(suffix) == 8 and suffix.isascii() and suffix.isalnum()
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    plan, fixtures = freeze(epoch)
    if not args.execute:
        save(run/'plan.json', plan)
        print('Prepared:', runner.digest(plan))
        return
    need(runner.digest(plan) == runner.digest(guard.load(run/'plan.json')), 'plan drift')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()
    start = now()
    deadline = start + SECONDS - RECOVERY
    budget(deadline)
    trial = measure
    if epoch in ('epoch51', 'epoch53', 'epoch55'):
        import deep256_fixed_trace as fixed
        trial = fixed.measure
    with h.window(run, work):
        arms = [trial(run, work, name, plan, fixtures, deadline) for name in plan['order']]
    with guard.locks():
        row, owner = h.admit()
        need(owner == guard.load(work/'restored.json'), 'recovery drift')
        h.attest(row, plan['cfg'], plan['binary'])
    elapsed = now() - start
    need(elapsed <= SECONDS, 'window exceeded budget')
    if epoch in ('epoch51', 'epoch53', 'epoch55'):
        decision = fixed.decide(arms)
    elif epoch in ('epoch47', 'epoch49'):
        import deep256_shared_writer as shared
        decision = shared.decide(arms, plan['names'], **_retry_options(epoch))
    elif epoch == 'epoch45':
        import deep256_local_edit as edit
        decision = edit.decide(arms, plan['names'])
    elif epoch == 'epoch43':
        import deep256_prefix_audit as audit
        decision = audit.decide(arms, plan['history'])
    else:
        decision = tail.decide(*arms) if plan['tail_chars'] else gate.decide(*arms)
    decision.update(restored=True, deployment=False, elapsed_s=elapsed)
    save(run/'decision.json', decision)
    print(json.dumps(decision, sort_keys=True))


if __name__ == '__main__':
    main()

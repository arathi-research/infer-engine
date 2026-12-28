"""Replay one coding continuation through the real T6 verifier, stock twice before CTA256."""
from functools import partial
import os
from pathlib import Path
import shutil
import sys

import deep256_campaign as campaign
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_mtp as mtp
from deep256_campaign_profile import Profile
import deep256_engine_ticket as lease
import deep256_isolation as isolation
from deep256_panel import digest, need
import deep256_verifier_build as build
from deep256_verifier_build import ISSUE, TRACK
import deep256_verifier_evidence as audit
import deep256_verifier_rows as rows

_RENDER = '37c19dc05c0ffa231e41a979748c170e2a98c43d6adc4593609d06c6dcca76bf'
_REQUEST = '3a7dc3f8cb3588fd776867c492ca77598fbcb9f40c284ea7c38f4040cffd2481'


def _tape(fixtures):
    fixture = campaign.repairs._fixtures(expanded=True)['utf8-clipping']
    body = campaign.off(fixture.task.prompt)
    need(fixture.task == campaign.tasks()[0] and digest(body) == _REQUEST and
         fixtures.measure(body) == (_RENDER, 193), 'changed first public 89 writer')
    prompt = list(fixtures.tok.encode(fixtures.render(body), parse_special=True))
    answer = f'```python\n{fixture.gold}\n```'
    teacher = list(fixtures.tok.encode(answer+'<|im_end|>', parse_special=True))
    schedule = rows.schedule(prompt, teacher)
    shape = [dict(i=w['i'], p=w['p'], t=w['t'], k=w['k'], input_sha256=guard.digest(w['inputs'])) for w in schedule]
    tape = dict(shape=shape, teacher=list(map(guard.digest, teacher)), answer=digest([answer, '', '']),
                inputs=guard.digest([guard.digest(v) for w in schedule for v in w['inputs']]), deadline_s=mtp.WRITER_S)
    return tape, body, prompt, teacher


def trial(stock, run):
    return dict(stock, exe=str(run/TRACK/'strata-B'))


def config(stock, run, label):
    need(label in audit.ORDER and not stock['extra_env'], 'unregistered verifier arm or environment')
    work = run/'comparison'
    env = dict(STRATA_SPEC_FIXED='1', STRATA_TAP_LAYERS=','.join(map(str, range(rows.LAYERS))),
               STRATA_TAP_FILE=str(work/label/'layers.tmp'), STRATA_FIXED_ROWS=str(work/label/'rows.tmp'),
               STRATA_FOLLOW=str(work/audit.FORCE))
    return dict(stock, exe=str(run/TRACK/('strata-'+label[0])), extra_env=env)


def native_inputs(run):
    m, _, _ = build.manifest(run)
    _, _, prior = build.predecessor(run.parent)
    return {lease.ticket(run, build), build.PIN, *prior, *map(Path, m['inputs'])}


def _recipe(stock, run, tape, checksum, pins):
    # Each worker only reads a 193-token prompt and a bounded forced reply.
    # Start no worker with less than its full admission reserve left.
    arm = 55
    remaining = [arm*n for n in range(len(audit.ORDER), 0, -1)]
    return dict(profile='SOLO', order=list(audit.ORDER), trial=trial(stock, run), binaries=pins,
                build_sha256=checksum, prior_evidence=build.EVIDENCE, tape=tape, retries=0,
                primary='first_difference', arm_s=arm, minimum_s=20+remaining[0], remaining_s=remaining)


def prepare(stock, run, fixtures):
    m, checksum, pins = build.manifest(run)
    down.verify_build(m)
    tape, _, _, _ = _tape(fixtures)
    return _recipe(stock, run, tape, checksum, pins)


def verify(plan):
    run = Path(plan['run'])
    grant = lease.permit(run, build)
    m, checksum, pins = build.manifest(run)
    spec = _recipe(plan['cfg'], run, plan['spec']['tape'], checksum, pins)
    inputs = plan['inputs']
    ticket = lease.ticket(run, build)
    binding = plan['cases'][1]
    need(plan['track'] == TRACK and plan['issue'] == ISSUE and plan['campaign'] == str(run) and
         'after_paging' not in plan and plan['seconds'] == guard.limit(TRACK) and plan['recovery'] == guard.RESERVE and
         plan['predecessor'] == grant['predecessor'] and plan['profile'] == 'SOLO' and plan['seed'] == 173 and
         plan['binary'] == down.PINS['helpfix'] == inputs[plan['cfg']['exe']]['sha'] and
         not plan['cfg']['extra_env'] and plan['trial'] == spec['trial'] and down._exact(plan['spec'], spec) and
         plan['stock_argv'] == Profile.SOLO.argv(plan['cfg']) and plan['argv'] == Profile.SOLO.argv(plan['trial']) and
         plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
         grant['build_sha256'] == checksum == inputs[str(run/TRACK/'build.json')]['sha'] and
         inputs[str(ticket)]['sha'] == down._digest(ticket) and inputs[str(build.PIN)]['sha'] == down._digest(build.PIN) and
         all(inputs[k]['sha'] == v['sha256'] for group in ('inputs', 'outputs') for k, v in m[group].items()) and
         binding == dict(name='utf8-clipping', request=_REQUEST, render=_RENDER, n=193, cap=campaign.CAP),
         'unbound fixed-work binary, schedule or rendering')


def arm_digest(plan, label, cfg):
    expected = config(plan['cfg'], Path(plan['run']), label)
    pin = build.pins()[label[0]]
    need(plan['issue'] == ISSUE and plan['track'] == TRACK and cfg == expected and
         plan['inputs'][cfg['exe']]['sha'] == plan['spec']['binaries'][label[0]] == pin,
         'unregistered fixed-work image or diagnostics')
    return pin


def _measure(chat, budget, emit, slots, abort, *, fixtures, body, binding, folder):
    taps = guard.owned(folder/'layers.tmp', mode=0o600)
    need(taps.st_size <= 32 << 20 and not os.path.lexists(folder/'rows.tmp'), 'invalid ready capture')
    writer, _ = mtp._send(chat, budget, emit, fixtures, binding['name'], body, binding, mtp.WRITER_S)
    emit(writer)
    return dict(writer=writer, ready=[taps.st_dev, taps.st_ino, taps.st_size])


def _reduce(folder, saved, prompt, teacher):
    captures, layers = (folder/name for name in audit.RAW)
    taps = guard.owned(layers, mode=0o600)
    need([taps.st_dev, taps.st_ino] == saved['ready'][:2] and taps.st_size <= 256 << 20 and
         guard.owned(captures, mode=0o600).st_size <= 384 << 20, 'oversized or replaced verifier capture')
    with captures.open('rb') as raw, layers.open('rb') as states:
        return rows.reduce_rows(raw, states, saved['ready'][2], prompt, teacher)


def execute(window, fixtures, validate):
    import deep256_host as h

    plan = window.plan
    tape, body, prompt, teacher = _tape(fixtures)
    need(down._exact(tape, plan['spec']['tape']) and shutil.disk_usage(window.run).free >= 17 << 30,
         'different proposal tape or insufficient capture reserve')
    payload = (','.join(map(str, teacher))+'\n').encode('ascii')
    binding = plan['cases'][1]

    def compare(win):
        force = win.work/audit.FORCE
        started = set()
        try:
            with force.open('xb') as f:
                f.write(payload)
                os.fchmod(f.fileno(), 0o400)
            for label, required in zip(audit.ORDER, plan['spec']['remaining_s'], strict=True):
                win.budget(required)
                h._router_closed()
                isolation.paused(h)
                need(guard.owned(force, mode=0o400).st_size == len(payload) and force.read_bytes() == payload,
                     'changed forced continuation')
                folder = win.work/label
                measure = partial(_measure, fixtures=fixtures, body=body, binding=binding, folder=folder)
                cfg = config(plan['cfg'], win.run, label)
                print('Starting fixed-input worker '+label, file=sys.stderr, flush=True)
                try:
                    saved = win.arm(label, cfg, measure, validate)
                    h._router_closed()
                    isolation.paused(h)
                    owner = h.guard.load(folder/'owner.json')['invocation']
                    need(owner not in started, 'reused worker')
                    started.add(owner)
                    receipt = _reduce(folder, saved, prompt, teacher)
                    h.save(folder/'fingerprints.json', receipt)
                finally:
                    for name in audit.RAW:
                        (folder/name).unlink(missing_ok=True)
                log = folder/'engine.log'
                need(guard.owned(log, mode=0o600).st_size <= 4 << 20, 'oversized engine log')
                proof = audit.native(log.read_text(), saved['writer'], binding, tape, receipt, label.startswith('B'))
                print('Released and audited '+label, file=sys.stderr, flush=True)
                if label == 'A1':
                    reference, baseline = receipt, proof
                elif not audit.compare(reference, receipt, baseline, proof)['same']:
                    print('First divergence at '+label+'; stopping comparison', file=sys.stderr, flush=True)
                    break
        finally:
            force.unlink(missing_ok=True)

    with isolation.suspend(h, window.run, window.work, track=TRACK):
        window.execute(compare)
    _, decision = lease.decision(window.run, down._digest(window.ledger.path), sys.modules[__name__])
    return decision['result']


if __name__ == '__main__':
    lease.main(sys.modules[__name__])

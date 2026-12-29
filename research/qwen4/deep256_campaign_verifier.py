"""Replay a fixed coding continuation with independently gated, private verifier images."""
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
import deep256_prefill_series as prefill
import deep256_step_score as steps
from deep256_scale_provenance import _pinned
import deep256_verifier_build as images
import deep256_verifier_evidence as audit
import deep256_verifier_rows as rows

_RENDER = '37c19dc05c0ffa231e41a979748c170e2a98c43d6adc4593609d06c6dcca76bf'
_REQUEST = '3a7dc3f8cb3588fd776867c492ca77598fbcb9f40c284ea7c38f4040cffd2481'
_TAPE = 'f60a8fd747b1caf1c20550261930f536a16c23cba519a34e2802637fb051a609'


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


def _reference_files(stage):
    control = stage.parent/'comparison'/'A1'
    return control/'fingerprints.json', control/'prompt.json'


def _step_reference(root, tape):
    # Derive the untapped control from the authenticated #93 A1 capture, not
    # from the first new arm: losing the layer dumps must not change its output.
    _, stage, _ = images.STEP.predecessor(root)
    outputs, prompt = _reference_files(stage)
    receipt = down._json(_pinned(outputs, 'ffdcf804d750b2c770f801f6e2027f7cb7a013565a0a8e10aac7ccd643936750'))
    residuals = down._json(_pinned(prompt, '510d91f1ee8a6110848a619b520a020aa124289c9d941f84c331e06aa6709157'))
    audit.validate_tape(receipt, tape)
    for window in receipt['windows']:
        for row in window['rows']:
            del row['layer_sha256']
    receipt['version'] = 2
    return dict(digest=guard.digest(receipt), prompt_sha256=guard.digest(residuals))


def _measure(chat, budget, emit, slots, abort, *, fixtures, body, binding, folder, timed):
    ready = None
    if timed:
        need(not os.path.lexists(folder/'layers.tmp'), 'layer dump enabled during timing')
    else:
        taps = guard.owned(folder/'layers.tmp', mode=0o600)
        need(taps.st_size <= 32 << 20, 'oversized layer dump at startup')
        ready = [taps.st_dev, taps.st_ino, taps.st_size]
    need(not os.path.lexists(folder/'rows.tmp') and not os.path.lexists(folder/audit.PROMPT),
         'invalid ready capture')
    writer, _ = mtp._send(chat, budget, emit, fixtures, binding['name'], body, binding, mtp.WRITER_S)
    emit(writer)
    return dict(writer=writer, ready=ready)


def _reduce(folder, saved, prompt, teacher):
    captures, layers = (folder/name for name in audit.RAW)
    need(guard.owned(captures, mode=0o600).st_size <= 384 << 20, 'oversized verifier capture')
    if saved['ready'] is None:
        need(not os.path.lexists(layers), 'unexpected layer dump')
        with captures.open('rb') as raw:
            return rows.reduce_rows(raw, None, None, prompt, teacher)
    taps = guard.owned(layers, mode=0o600)
    need([taps.st_dev, taps.st_ino] == saved['ready'][:2] and taps.st_size <= 256 << 20,
         'oversized or replaced layer capture')
    with captures.open('rb') as raw, layers.open('rb') as states:
        return rows.reduce_rows(raw, states, saved['ready'][2], prompt, teacher)


def _role(label):
    # D and A differ only in prompt placement. Only B replaces graph nodes.
    return 'B' if label.startswith('B') else 'A'


class Study:
    """Fixed-work studies share an input tape, not a budget or a worker."""
    audit = audit

    def __init__(self, build):
        self.build = build
        self.timed = build.TRACK == guard.STEP
        self.prompt = self.timed or build.TRACK == guard.PREFILL
        self.order = audit.order(build.TRACK)

    def trial(self, stock, run):
        return dict(stock, exe=str(run/self.build.TRACK/'strata-B'))

    def config(self, stock, run, label):
        need(label in self.order and not stock['extra_env'], 'unregistered verifier arm or environment')
        work = run/'comparison'
        env = dict(STRATA_SPEC_FIXED='1', STRATA_FIXED_ROWS=str(work/label/'rows.tmp'),
                   STRATA_FOLLOW=str(work/audit.FORCE))
        if not self.timed:
            env.update(STRATA_TAP_LAYERS=','.join(map(str, range(rows.LAYERS))),
                       STRATA_TAP_FILE=str(work/label/'layers.tmp'))
        elif label in steps.PROBES:
            env['STRATA_STEP_SPANS'] = '1'
        if self.prompt:
            env['STRATA_PREFILL_ROWS'] = str(work/label/audit.PROMPT)
            if not label.startswith('D'):
                env['STRATA_PREFILL_CPU_SHARE'] = '0'
        return dict(stock, exe=str(run/self.build.TRACK/('strata-'+_role(label))), extra_env=env)

    def native_inputs(self, run):
        m, _, _ = self.build.manifest(run)
        _, stage, prior = self.build.predecessor(run.parent)
        if self.timed:
            prior.update(_reference_files(stage))
        return {lease.ticket(run, self.build), self.build.PIN, *prior, *map(Path, m['inputs'])}

    def _recipe(self, stock, run, tape, checksum, pins):
        need(guard.digest(tape) == _TAPE, 'changed public 91 verifier inputs')
        # Reserve a complete start, short writer and drain before each worker.
        # The independent 180 s recovery reserve is never part of these times.
        arm = 38 if self.prompt else 55
        remaining = [arm*n for n in range(len(self.order), 0, -1)]
        spec = dict(profile='SOLO', order=list(self.order), trial=self.trial(stock, run), binaries=pins,
                    build_sha256=checksum, prior_evidence=self.build.EVIDENCE, tape=tape, retries=0,
                    primary='prompt_and_verifier_repeat' if self.prompt else 'first_difference',
                    arm_s=arm, minimum_s=20+remaining[0], remaining_s=remaining)
        if self.timed:
            spec.update(primary='synchronized_t6_ns', reference=_step_reference(run.parent, tape),
                        probe_arms=list(steps.PROBES), first_scored_window=2)
        return spec

    def prepare(self, stock, run, fixtures):
        m, checksum, pins = self.build.manifest(run)
        down.verify_build(m)
        tape, _, _, _ = _tape(fixtures)
        return self._recipe(stock, run, tape, checksum, pins)

    def verify(self, plan):
        run = Path(plan['run'])
        grant = lease.permit(run, self.build)
        m, checksum, pins = self.build.manifest(run)
        spec = self._recipe(plan['cfg'], run, plan['spec']['tape'], checksum, pins)
        inputs = plan['inputs']
        ticket = lease.ticket(run, self.build)
        pin = images.source_root(m)/self.build.PIN.name
        binding = plan['cases'][1]
        track = self.build.TRACK
        need(plan['track'] == track and plan['issue'] == self.build.ISSUE and plan['campaign'] == str(run) and
             'after_paging' not in plan and plan['seconds'] == guard.limit(track) and plan['recovery'] == guard.RESERVE and
             plan['predecessor'] == grant['predecessor'] and plan['profile'] == 'SOLO' and plan['seed'] == 173 and
             plan['binary'] == down.PINS['helpfix'] == inputs[plan['cfg']['exe']]['sha'] and
             not plan['cfg']['extra_env'] and plan['trial'] == spec['trial'] and down._exact(plan['spec'], spec) and
             plan['stock_argv'] == Profile.SOLO.argv(plan['cfg']) and plan['argv'] == Profile.SOLO.argv(plan['trial']) and
             plan['minimum_s'] == spec['minimum_s'] and plan['arm_s'] == spec['arm_s'] and
             grant['build_sha256'] == checksum == inputs[str(run/track/'build.json')]['sha'] and
             inputs[str(ticket)]['sha'] == down._digest(ticket) and inputs[str(pin)]['sha'] == down._digest(self.build.PIN) and
             all(inputs[k]['sha'] == v['sha256'] for group in ('inputs', 'outputs') for k, v in m[group].items()) and
             binding == dict(name='utf8-clipping', request=_REQUEST, render=_RENDER, n=193, cap=campaign.CAP),
             'unbound fixed-work binary, schedule or rendering')

    def arm_digest(self, plan, label, cfg):
        expected = self.config(plan['cfg'], Path(plan['run']), label)
        role = _role(label)
        pin = self.build.pins()[role]
        need(plan['issue'] == self.build.ISSUE and plan['track'] == self.build.TRACK and cfg == expected and
             plan['inputs'][cfg['exe']]['sha'] == plan['spec']['binaries'][role] == pin,
             'unregistered fixed-work image or diagnostics')
        return pin

    def execute(self, window, fixtures, validate):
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
            comparison = audit.comparison(plan)
            try:
                with force.open('xb') as f:
                    f.write(payload)
                    os.fchmod(f.fileno(), 0o400)
                for label, required in zip(self.order, plan['spec']['remaining_s'], strict=True):
                    win.budget(required)
                    h._router_closed()
                    isolation.paused(h)
                    need(guard.owned(force, mode=0o400).st_size == len(payload) and force.read_bytes() == payload,
                         'changed forced continuation')
                    folder = win.work/label
                    measure = partial(_measure, fixtures=fixtures, body=body, binding=binding,
                                      folder=folder, timed=self.timed)
                    cfg = self.config(plan['cfg'], win.run, label)
                    print('Starting fixed-input worker '+label, file=sys.stderr, flush=True)
                    try:
                        saved = win.arm(label, cfg, measure, validate)
                        h._router_closed()
                        isolation.paused(h)
                        owner = h.guard.load(folder/'owner.json')['invocation']
                        need(owner not in started, 'reused worker')
                        started.add(owner)
                        residuals = None
                        if self.prompt:
                            guard.owned(folder/audit.PROMPT, mode=0o600)
                            with (folder/audit.PROMPT).open('rb') as stream:
                                residuals = prefill.reduce_prompt(stream)
                            h.save(folder/'prompt.json', residuals)
                        receipt = _reduce(folder, saved, prompt, teacher)
                        h.save(folder/'fingerprints.json', receipt)
                    finally:
                        for name in comparison.raw:
                            (folder/name).unlink(missing_ok=True)
                    log = folder/'engine.log'
                    need(guard.owned(log, mode=0o600).st_size <= 4 << 20, 'oversized engine log')
                    stop = comparison.add(label, log.read_text(), saved['writer'], binding, tape, receipt, residuals)
                    print('Released and audited '+label, file=sys.stderr, flush=True)
                    if stop:
                        print('Comparison closed at '+label, file=sys.stderr, flush=True)
                        break
            finally:
                force.unlink(missing_ok=True)

        with isolation.suspend(h, window.run, window.work, track=self.build.TRACK):
            window.execute(compare)
        _, decision = lease.decision(window.run, down._digest(window.ledger.path), self)
        return decision['result']


VERIFIER = Study(images.VERIFIER)
PREFILL = Study(images.PREFILL)
STEP = Study(images.STEP)
STUDIES = {s.build.TRACK: s for s in (VERIFIER, PREFILL, STEP)}

if __name__ == '__main__':
    lease.main(VERIFIER, PREFILL, STEP)

#!/usr/bin/env python3
"""One exclusive A/B/A prompt lookup ablation. Never persist reconstructed model text."""
import argparse
import json
import os
from pathlib import Path
import signal

import deep256_host as h
from deep256_host import guard, need, now, record, save
import deep256_panel as p
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_repeat as repeat
import deep256_retry as retry
import deep256_traces as traces
import run_deep256 as runner
from run_deep256_repairs import budget

INPUTS = {
    'plan.json': '10ca293f538999197396c472a4a384b587ebaeb0ec2cd6d8db1b7fe9d52a256e',
    'comparison/stock/coding.json': '8251dd5b8b9041878bae3e338faa2062321a5fc53d4a6266d229a52a58f44a52',
    'comparison/stock/002-targeted.json': '9d2e5e4e133dd64afe7137cc75b4be0bb13cac7808fea15f78c50c1d34dffd3c',
    'comparison/stock/006-targeted.json': '5caec6d4e1fcd651c101e090477f56bb30bbfdafb4eee87d714747f54e501ad4',
}
ORDER = ('A1','B','A2')
SECONDS = 1500


def required_path(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(name + ' must name the required historical artifact')
    return Path(value)


def parent_path():
    return required_path('DEEP256_REPEAT_PARENT')


def stock_path():
    return parent_path()/'comparison/stock'


def freeze():
    parent_path_ = parent_path()
    inputs = {parent_path_/name: digest for name, digest in INPUTS.items()}
    for path, digest in inputs.items():
        need(guard.sha(path) == digest, 'prior evidence drift: ' + path.name)
    prior = guard.load(parent_path_/'plan.json')
    for name, digest in prior['sources'].items():
        need(guard.sha(h.R/name) == digest, 'prior source drift: ' + name)
    parent, fixtures = runner.frozen(parent_path_, p)
    need(runner.digest(parent) == prior['parent'] and h.rt.picker_authority(h.MODEL) == h.OLD, 'parent drift')
    need(repairs.preflight(expanded=True) == prior['repairs'], 'repair controls changed')
    stock = runner.changed(parent['cfg'], 'STRATA_DETERMINISTIC', '1')
    need(stock == prior['cfg'] and guard.sha(Path(stock['exe'])) == prior['binary'], 'stock recipe changed')
    off = runner.changed(stock, 'suffix-draft', '0')
    sources = {f.name:guard.sha(f) for f in (Path(__file__),Path(repeat.__file__))}
    plan = dict(previous=runner.digest(prior), inputs={str(k):v for k,v in inputs.items()}, sources=sources,
                binary=prior['binary'], configs=dict(A1=stock, B=off, A2=stock), order=list(ORDER),
                seconds=SECONDS, repeats=repeat.REPEATS, roles=list(repeat.ROLES))
    return plan, parent['cfg'], fixtures


class Replay:
    def __init__(self, fixtures):
        self.f = fixtures
        self.seed = fixtures.code(240000, 'tune-seed', checkpoint=True)
        self.coding = guard.load(stock_path()/'coding.json')
        tasks = {t.name:t for t in repairs.tasks(expanded=True)}
        self.aligned, self.writer = tasks['batch-completeness'], tasks['first-writer-latency']
        prior = {r['name']:r for r in guard.load(stock_path()/'002-targeted.json')['rows']}
        self.expected = dict(aligned=prior[self.aligned.name]['calls'][0],
                             writer=prior[self.writer.name]['calls'][0], retry=prior[self.writer.name]['calls'][1])
        self.history = None
        self.bodies = {}
        self.reference = {}

    def setup(self, chat):
        panel = p._Panel(chat, self.f)
        seed = panel.measure('tune-seed', self.seed, target=240000)
        if self.history is None:
            need(p.digest(seed['content']) == self.coding['fingerprints']['tune-seed']['content'], 'seed reply drift')
            self.history = [*self.seed['messages'], p.message('assistant', seed['content'])]
        # Absorb the immediate continuation cache hit before measuring checkpoint restores.
        prime = p._user(p._salt('tune-0') + '\nImplement a second version. ' + p.CODE)
        panel.measure('tune-0', p._body([*self.history,prime],320,reuse=True), warm=220000, timed=True)
        for sample, prior in zip(panel.samples, self.coding['samples'][:2], strict=True):
            need(sample['prompt_sha256'] == prior['prompt_sha256'], 'seed or prime input drift')
        return dict(samples=panel.samples, fingerprints=panel.fingerprints)

    def bind(self, role, text, cap):
        expected = self.expected[role]
        need(p.digest(text) == expected['prompt'] and cap == expected['cap'], 'prompt reconstruction failed: '+role)
        body = p._body([*self.history, p._user(text)], cap, reuse=True)
        self.bodies[role] = (body, p.digest(body))

    def sample(self, chat, role):
        body, identity = self.bodies[role]
        row = chat(body)
        expected = self.expected[role]
        n,out,cached = p.native_counts(row['usage'], row['timings'])
        need(row['model'] in p.MODELS and n == expected['n'] and cached == expected['cached'] == 240006
             and out <= expected['cap'] and row['wall_decode_tps'] and not row['reasoning'] and not row['call_id']
             and (row['finish']=='stop' or (row['finish']=='length' and out==expected['cap'])), 'invalid replay response')
        content = row['content']
        answer = p.digest(content)
        if role == 'writer' and 'retry' not in self.bodies:
            need(answer == expected['answer'], 'original failed writer did not reproduce')
        if role not in self.reference:
            self.reference[role] = (answer, self.f.tok.encode(content, parse_special=True))
        initial, tokens = self.reference[role]
        difference = None if answer == initial else repeat.first_difference(tokens, self.f.tok.encode(content, parse_special=True))
        receipt = dict(role=role, body=identity, answer=answer, end=row['finish'], n=n, out=out, cached=cached,
                       first_difference_vs_a1=difference, accepted=row['timings']['draft_n_accepted'],
                       offered=row['timings']['draft_n'], wall_s=row['wall_s'], tps=row['wall_decode_tps'])
        return content, receipt

    def triplet(self, chat):
        def grade(task, reply):
            return repairs.grade(task, reply, expanded=True)

        def replay(role, task):
            answer, row = self.sample(chat, role)
            row.update(grade(task, answer))
            return row

        if not self.bodies:
            self.bind('aligned', self.aligned.prompt, 1536)
            aligned = replay('aligned', self.aligned)

            def capture(role, prompt, cap):
                self.bind(role, prompt, cap)
                return self.sample(chat, role)

            # Use the original failure-feedback path once. Subsequent writers, including B,
            # are measured independently and never allowed to change the frozen retry.
            result = prod.repair(self.writer, 'targeted', capture, grade, feedback=retry.feedback, writer_cap=1536)
            need(len(result['calls']) == 2, 'missing initial failure')
            return [aligned, *(dict(call, ok=check['ok'], reason=check['reason'])
                               for call,check in zip(result['calls'], result['checks'], strict=True))]
        return [replay('aligned',self.aligned), replay('writer',self.writer), replay('retry',self.writer)]


def measure(run, work, name, plan, replay, deadline):
    budget(deadline)
    arm = work/name
    arm.mkdir()
    cfg = plan['configs'][name]
    save(arm/'config.json', dict(cfg=cfg, fixtures=replay.f.digest))
    h.coord.set_gpu_state('running', name, run.name, 'deep256')
    record(run, 'launch', arm=name)
    rows = []
    with h.private_trial(arm, cfg, plan['binary']) as (mon, key, startup):
        save(arm/'warmup.json', dict(startup_s=startup, warmup_s=runner.warm(mon,key)))

        def chat(body):
            budget(deadline)
            row = mon.chat(key,body)
            runner.append_sample(arm,row)
            return row

        save(arm/'setup.json', replay.setup(chat))
        for i in range(repeat.REPEATS):
            triplet = replay.triplet(chat)
            rows.extend(triplet)
            h.append(arm/'triplets.jsonl', iteration=i+1, rows=triplet)
        budget(deadline)
    need(traces.released(arm), 'missing release evidence')
    log = (arm/'engine.log').read_text(errors='replace')
    need('deterministic mode ON' in log, 'deterministic routing missing')
    repeat.attribute(log, rows, lookup=name!='B')
    summary = repeat.summarize(rows)
    result = runner.safe_result(dict(rows=rows, summary=summary, log_sha256=guard.sha(arm/'engine.log')),mon,startup)
    save(arm/'result.json',result)
    need(result['safety_ok'], 'unsafe measurements')
    record(run, 'measured', arm=name, summary=summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    run = args.run
    need(run == run.resolve(strict=True) and run.parent == h.D and run.name.startswith('epoch20-')
         and run.stat().st_uid == os.getuid() and run.stat().st_mode & 0o777 == 0o700, 'private epoch directory')
    plan, live, fixtures = freeze()
    replay = Replay(fixtures)
    if not args.execute:
        save(run/'plan.json',plan)
        print('Prepared:', runner.digest(plan))
        return
    need(plan == guard.load(run/'plan.json'), 'plan drift')
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig, lambda *_: h.cancelled.set())
    work = run/'comparison'
    work.mkdir()
    deadline = now()+SECONDS
    budget(deadline)
    with h.window(run, work):
        summaries = [measure(run, work, name, plan, replay, deadline) for name in ORDER]
    with guard.locks():
        row, owner = h.admit()
        need(owner == guard.load(work/'restored.json'), 'recovery drift')
        h.attest(row, live, plan['binary'])
    result = dict(repeat.decide(*summaries), elapsed_s=SECONDS-(deadline-now()), restored=True)
    save(run/'decision.json', result)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()

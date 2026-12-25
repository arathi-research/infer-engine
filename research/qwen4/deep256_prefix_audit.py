"""Independent holdouts for changed submissions and a second coding repository."""
import ast
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import tempfile

import deep256_hidden_cases as hidden
import deep256_panel as p
import deep256_prefix_repairs as workload
import deep256_prefix_tail as tail
import deep256_productivity as prod
import deep256_repairs as repairs
import deep256_transfer_cases as transfer


RECEIPTS = {
    'A1': '247760ce7fff55841abd95a68bd91b3f1bf5c2eca06700f12660ab7ebbbca198',
    'B': 'df97be59f5bdbe80a10d85d204b3818ba89a801761c1183242191ffafc4de35a',
    'A2': 'b1bc63d8bb2818835a61e759bf3438c57f8a9a9524fb34d794f5a2221728237b',
}


def history():
    """Keep both sides of each changed attempt. A retry can have a different input."""
    value = os.environ.get('DEEP256_PREFIX_AUDIT_PRIOR')
    if not value:
        raise SystemExit('DEEP256_PREFIX_AUDIT_PRIOR must name the historical epoch 41 run directory')
    prior = Path(value)
    previous = {}
    for arm, expected in RECEIPTS.items():
        data = (prior/'comparison'/arm/'result.json').read_bytes()
        p.need(repairs._sha(data) == expected, 'epoch 41 receipt drift')
        rows = p._json(data)['repairs']['rows']
        previous[arm] = {(row['name'], call['role']): [call['prompt'], call['answer']]
                         for row in rows for call in row['calls']}
    p.need(previous['A1'] == previous['A2'] and previous['A1'].keys() == previous['B'].keys(),
           'unpaired historical submissions')
    changed = [key for key, value in previous['B'].items() if value[1] != previous['A1'][key][1]]
    p.need({key[0] for key in changed} == hidden.CASES.keys(), 'missing historical holdouts')
    return {arm: {':'.join(key): calls[key] for key in changed} for arm, calls in previous.items()}


def _suite(task, gold, broken, helpers, cases):
    fn, = ast.parse(gold).body
    suite = dict(name=fn.name, params=[a.arg for a in fn.args.args], helpers=helpers,
                 inputs=[args for args, _ in cases])
    results = [['ValueError', str(x)] if isinstance(x, ValueError) else ['return', x] for _, x in cases]
    return repairs._Fixture(task, gold, broken, json.dumps(suite, allow_nan=False).encode(),
                            repairs._sha(repairs._json(results)), repairs._sha(gold.encode()))


@lru_cache(maxsize=1)
def suites():
    original = repairs._fixtures(True)
    holdouts, extra = {}, {}
    for name, cases in hidden.CASES.items():
        base = original[name]
        suite = json.loads(base.cases)
        p.need(not any(args in suite['inputs'] for args, _ in cases), 'repeated holdout: ' + name)
        holdouts[name] = _suite(base.task, base.gold, base.broken, suite['helpers'], cases)
    for name, contract, gold, broken, cases in transfer.PROBLEMS:
        prompt = (f'Repair this Python function.\n{contract}\n\nBroken function:\n```python\n{broken}\n```\n\n'
                  'Return one replacement function in a single fenced block labelled python and no other text. '
                  'Keep the exact signature. Make a minimal fix. Do not mutate inputs. No imports, I/O, decorators, '
                  'extra definitions or introspection.')
        extra[name] = _suite(repairs.Task(name, prompt), gold, broken, '', cases)
    p.need(len(extra) == 6 and not extra.keys() & original.keys(), 'invalid transfer tasks')
    return holdouts, extra


def check(fixture, reply):
    # The frozen epoch-18 grader selects a fixed task registry. Use the same
    # isolated checker with separate inputs; no expected output enters the mount.
    block = re.fullmatch(r'```python[ \t]*\r?\n(.+\n)```', reply.strip(), re.S)
    if len(reply) > 16384 or not block or '```' in block[1]:
        return dict(ok=False, reason='Return just one python fenced code block.')
    with tempfile.TemporaryDirectory(prefix='repair-') as tmp:
        path = Path(tmp)
        (path/'replacement.txt').write_text(block[1], encoding='utf-8')
        (path/'cases.json').write_bytes(fixture.cases)
        result = repairs.SANDBOX.run_check(repairs.CHECK, path, 'repair')
    p.need(result['ok'] and result['exit_code'] == 0 and not result['stderr']
           and not result['output_truncated'] and 'error' not in result, 'holdout sandbox failure')
    out = result['stdout']
    if re.fullmatch(r'outputs:[0-9a-f]{64}\n', out):
        ok = out == 'outputs:' + fixture.outputs_sha256 + '\n'
        return dict(ok=ok, reason='' if ok else repairs.MISMATCH)
    p.need(out.endswith('\n') and out[:-1] in repairs.FAILURES, 'invalid holdout receipt')
    return dict(ok=False, reason=repairs.FAILURES[out[:-1]])


def preflight():
    manifest = {}
    for group in suites():
        for name, fixture in group.items():
            good, bad = [check(fixture, f'```python\n{code}\n```') for code in (fixture.gold, fixture.broken)]
            p.need(good['ok'] and bad == dict(ok=False, reason=repairs.MISMATCH),
                   f'control rejected: {name}: {good}, {bad}')
            manifest[name] = dict(prompt=p.digest(fixture.task.prompt), cases=len(json.loads(fixture.cases)['inputs']),
                                  inputs=repairs._sha(fixture.cases), outputs=fixture.outputs_sha256)
    return manifest


def measure(chat, fixtures, pin, *, repair=prod.repair):
    holdouts, extra = suites()
    observed = {name: [] for name in holdouts}

    def grade(task, reply):
        result = repairs.grade(task, reply, expanded=True)
        if task.name in holdouts:
            audit = check(holdouts[task.name], reply)
            observed[task.name].append(dict(answer=p.digest(reply), ok=audit['ok']))
        return result  # Never expose hidden outcomes to retries.

    original = workload.workload(chat, fixtures, repairs.tasks(expanded=True), grade, pin=pin, repair=repair)
    new = workload.workload(chat, fixtures, [f.task for f in extra.values()],
                            lambda task, reply: check(extra[task.name], reply), pin=pin, repair=repair)
    return dict(repairs=original, holdouts=observed, transfer=new)


def coverage(arm, targets):
    rows = arm['repairs']['rows']
    audit = arm['holdouts']
    p.need(audit.keys() == hidden.CASES.keys() and audit.keys() <= {r['name'] for r in rows},
           'incomplete hidden grading')
    matched, failures, solved = {}, [], set()
    for row in rows:
        name = row['name']
        if name in audit:
            for call, grade, probe in zip(row['calls'], row['checks'], audit[name], strict=True):
                p.need(call.get('submission', call['answer']) == probe['answer'] and type(probe['ok']) is bool,
                       'unbound hidden grade')
                key = name + ':' + call['role']
                if targets.get(key) == [call['prompt'], call['answer']]:
                    matched[key] = probe['ok']
                if grade['ok'] and not probe['ok']:
                    failures.append(key)
        if row['checks'][-1]['ok'] and (name not in audit or audit[name][-1]['ok']):
            solved.add(name)
    return matched, failures, solved


def decide(arms, history):
    decision = tail.decide(*arms)
    reasons, metrics = decision['reasons'], decision['metrics']
    joint, matched, misses = [], [], []
    for key, arm in zip(RECEIPTS, arms, strict=True):
        hits, failures, solved = coverage(arm, history[key])
        if hits.keys() != history[key].keys():
            reasons.append('incomplete historical coverage: ' + key)
        if failures:
            reasons.append('accepted answer failed holdout: ' + key)
        joint.append(solved)
        matched.append(hits)
        misses.append(failures)
    panels = [arm['transfer'] for arm in arms]
    names = [name for name, *_ in transfer.PROBLEMS]
    for panel in panels:
        p.need([row['name'] for row in panel['rows']] == names
               and panel['signature'] == workload._signature(panel['rows']), 'invalid transfer evidence')
    new_solves = [{r['name'] for r in panel['rows'] if r['checks'][-1]['ok']} for panel in panels]
    for label, (a, b, c) in [('joint', joint), ('transfer', new_solves)]:
        if (a | c) - b:
            reasons.append(label + ' solve loss')
    signatures = [panel['signature'] for panel in panels]
    if len(set(signatures)) != 1:
        reasons.append('transfer signature drift')
    rates = [3600 * len(solved) / panel['summary']['seconds'] for solved, panel in zip(new_solves, panels)]
    if not rates[1] > max(rates[0], rates[2]):
        reasons.append('transfer rate did not beat both controls')
    caches = [[r['calls'][0]['cached'] for r in panel['rows']] for panel in panels]
    extra = [b - max(a, c) for a, b, c in zip(*caches)]
    if min(extra[1:]) <= 0:
        reasons.append('no incremental transfer reuse')
    metrics.update(joint_solved=list(map(len, joint)), historical_matches=matched, hidden_losses=misses,
                   transfer_solved=list(map(len, new_solves)), transfer_rates=rates, transfer_extra=extra[1:])
    decision['passed'] = not reasons
    return decision

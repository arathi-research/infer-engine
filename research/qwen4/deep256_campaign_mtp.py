"""Mirrored, cold-worker draft attribution. Never changes the picker recipe."""
from functools import partial
import hashlib
import json
import re
from time import monotonic as now

import deep256_campaign as c
import deep256_campaign_exposure as exposure
import deep256_campaign_guard as guard
import deep256_campaign_pairs as pairs
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
from deep256_campaign_profile import Profile
from deep256_panel import need


class _Worker:
    """One fixed solo transform. Stock admission and restoration still use Profile.SOLO."""
    model, width, context = Profile.SOLO.value
    slots = Profile.SOLO.slots

    def __init__(self, stock, mode):
        cmd = Profile.SOLO.argv(stock)
        args = stock['args']
        need(mode in pairs.PAIRS and not stock['extra_env'] and stock['mtp'] is True and
             args[-6] == '--mtp' and args[-4:] == ['--spec', '4', '--spec-min-p', '0.5'] and
             not any(flag.startswith(('--draft', '--suffix', '--lookup', '--mtp', '--spec'))
                     for flag in args[:-6]), 'unapproved draft baseline')
        # A native IQ pack needs --spec even with no drafter. Keep the same
        # verifier ceiling, but remove both the MTP source and prompt lookup.
        trial = args if mode == 'S' else [*args, '--suffix-draft', '0']
        if mode == 'N':
            trial = [*args[:-6], '--spec', '4', '--suffix-draft', '0']
        self.cfg = dict(stock, args=trial, mtp=mode != 'N', drafting='off' if mode == 'N' else 'mtp')
        self.identity = guard.digest(self.cfg)
        self.command = [*cmd[:2], *trial, *cmd[2+len(args):]]

    def argv(self, cfg):
        need(guard.digest(cfg) == self.identity, 'private draft configuration changed')
        return self.command


def prepare(stock):
    # Startup, warm panel (including sandbox and tool), and ten-sample drain.
    costs = [30 + (60 if arm[0] == 'N' else 40) + 15 for arm in pairs.ORDER]
    checks = [c.checks(task) for task in c.tasks()]
    reserve = max(checks) * c.CHECK_SECONDS
    return dict(order=list(pairs.ORDER), profile='SOLO', checks=checks, check_s=c.CHECK_SECONDS,
                primary='M_vs_N', secondary='S_vs_M', retries=0, cache_prompt=False, strata_checkpoint=False,
                deadlines_s=dict(warm=WARM_S, writer=WRITER_S, tool=TOOL_S),
                minimum_s=20+sum(costs)+reserve, arm_s=min(costs)+reserve,
                remaining_s=[sum(costs[i:])+reserve for i in range(len(costs))],
                commands={mode: _Worker(stock, mode).command for mode in pairs.PAIRS})


def _send(chat, budget, emit, fixtures, name, body, binding, limit, reserve=0):
    need(c.p.digest(body) == binding['request'] and body['max_tokens'] == binding['cap'] and
         body['cache_prompt'] is False and body['strata_checkpoint'] is False, 'writer input drift')
    need(budget() > limit+reserve, 'insufficient request and grading time')
    deadline = now()+limit

    def check():
        left = min(deadline-now(), budget()-reserve)
        need(left > 0, 'request over deadline or grading reserve')
        return left

    row = chat(body, check=check)
    try:
        check()
        render = c.validate(row, body, fixtures)
        need(render == binding['render'] and row['prompt_tokens'] == binding['n'] and
             row['cached_tokens'] == 0, 'prompt identity or cache mismatch')
        if name == 'warm':
            need(row['content'].strip() == 'OK', 'incorrect warm-up')
        return c.sample(name, body, row, render), row['content']
    except c.p.Invalid:
        emit(c.unscored(name, row, rejected=True))
        raise


def _measure(chat, budget, emit, slots, abort, *, fixtures, manifest):
    send = partial(_send, chat, budget, emit, fixtures)
    warm, _ = send('warm', c.off('Reply with exactly OK.', 32), manifest[0], WARM_S)
    emit(warm)
    cases = []
    start = now()
    for task, binding in zip(c.tasks(), manifest[1:23], strict=True):
        reserve = c.checks(task)*c.CHECK_SECONDS
        sent = now()
        row, text = send(task.name, c.off(task.prompt), binding, WRITER_S, reserve)
        need(budget() > reserve, 'late grader admission')
        grading = now()
        verdict = c.grade(task, text)
        done = now()
        need(done-grading <= reserve, 'grading exceeded reserve')
        budget()
        row.update(verified=verdict['verified'], primary=verdict['ok'], holdout=verdict['holdout'],
                   code=verdict['code'], verdict_s=done-sent)
        cases.append(row)
        emit(row)
    tool_start = now()
    tool, _ = send('tool', c.tool_body(), manifest[23], TOOL_S)
    emit(tool)
    end = now()
    return dict(cases=cases, warm=warm, tool=tool, tool_s=end-tool_start, wall_s=end-start)


def _audit(folder, mode, panel):
    log = folder/'engine.log'
    guard.owned(log, mode=0o600)
    data = log.read_bytes()
    text = data.decode()
    result = exposure.audit(mode, text, [panel['warm'], *panel['cases'], panel['tool']])
    # Removing a draft head may change expert residency even with the same
    # --expert-cache auto. Report that covariate rather than assume equality.
    slots = re.findall(r'^strata generate: expert cache (\d+) slots,', text, re.MULTILINE)
    result.update(expert_slots=int(slots[0]) if len(slots) == 1 else None,
                  log_sha256=hashlib.sha256(data).hexdigest())
    return result


def execute(window, fixtures, validate):
    def compare(win):
        plan = win.plan
        spec = plan['spec']
        need(plan['track'] == guard.STUDY and spec == dict(prepare(plan['cfg']), parent=spec['parent']) and
             c.manifest(fixtures) == plan['cases'], 'draft comparison plan drift')
        measure = partial(_measure, fixtures=fixtures, manifest=plan['cases'])
        panels, sources, owners = {}, {}, set()
        for label, required in zip(pairs.ORDER, spec['remaining_s'], strict=True):
            win.budget(required)
            worker = _Worker(plan['cfg'], label[0])
            win.profile = worker
            try:
                panels[label] = win.arm(label, worker.cfg, measure, validate)
            finally:
                win.profile = Profile.SOLO
            folder = win.work/label
            owner = json.loads((folder/'owner.json').read_bytes())['invocation']
            need(owner and owner not in owners, 'reused worker generation')
            owners.add(owner)
            sources[label] = _audit(folder, label[0], panels[label])
        return dict(pairs.compare(panels, plan['cases']), exposure=sources, passed=False)

    return window.execute(compare)

"""One-deep CPU grading pipeline; the owner alone sends and records cases."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import current_thread, main_thread
from time import monotonic_ns

import deep256_campaign as c
from deep256_campaign_profile import Profile
from deep256_nano_panel import CHECK_SECONDS
from deep256_panel import need

ARMS = ('A1', 'B', 'A2')
BLOCKS = (4, 4, 4, 4, 4, 2)
NS = 1_000_000_000
WRITER_S, TOOL_S, WARM_S = 25, 10, 6
FAILURES = frozenset(('format', 'mismatch', *c.repairs.FAILURES))
# Admission envelopes; retain the full per-check reserve at each live admission.
MINIMUM_S, ARM_S = 325, 175


def prepare(run, track, fixtures):
    need(track == 'cpu-overlap', 'wrong grading track')
    roster = c.tasks()
    return dict(profile=Profile.SOLO.name, minimum_s=MINIMUM_S, arm_s=ARM_S, order=list(ARMS),
                tasks=[task.name for task in roster], blocks=list(BLOCKS), primary='verified/h',
                release='block', overlap={arm: arm == 'B' for arm in ARMS}, retries=0,
                cache_prompt=False, strata_checkpoint=False, tool_index=0,
                checks=[c.checks(task) for task in roster], check_s=CHECK_SECONDS,
                writer_s=WRITER_S, tool_s=TOOL_S, warm_s=WARM_S)


def _grade(task, text, stamp):
    start = stamp()
    verdict = c.grade(task, text)
    return start, stamp(), verdict['ok'], verdict['verified'], verdict['code'], verdict['holdout']


def _verdict(row, required):
    primary, verified, code, holdout = (row[k] for k in ('primary', 'verified', 'code', 'holdout'))
    need(type(primary) is bool and type(verified) is bool and
         (type(holdout) is bool if required else holdout is None) and
         verified == (primary and holdout is not False) and
         (code == ('pass' if verified else 'holdout') if primary else code in FAILURES),
         'invalid primary or holdout verdict')


def measure(chat, budget, emit, slots, abort, *, fixtures, overlap):
    need(current_thread() is main_thread(), 'not the panel owner')
    roster = c.tasks()  # Loads both fixture registries on the owner, before the pool starts.
    work = [(task, c.off(task.prompt), c.checks(task)*CHECK_SECONDS) for task in roster]
    tool_body = c.tool_body()
    cases, ends = [], []
    pending = None

    def stamp():
        return monotonic_ns()-origin

    def completed(job):
        future, _, submitted, reserve, _ = job
        result = future.result()
        need(result[1]-submitted <= reserve*NS, 'grade exceeded reserved time')
        return result

    def send(body, limit, reserve=0):
        def available():
            left = budget()-reserve
            if pending is not None:
                if pending[0].done():
                    completed(pending)  # Propagate checker failures while the next SSE is active.
                else:
                    _, _, submitted, reserved, _ = pending
                    need(stamp()-submitted < reserved*NS, 'pending grade exceeded reserve')
                    left -= reserved
            return left

        need(available() > limit, 'insufficient send and grading reserve')
        start = stamp()
        deadline = start+limit*NS

        def check():
            remaining = min(available(), (deadline-stamp())/NS)
            need(remaining > 0, 'send exceeded its reserved time')
            return remaining

        row = chat(body, check=check)
        end = stamp()
        check()
        return row, [start, end]

    def collect():
        nonlocal pending
        future, case, submitted, reserve, released = pending
        join_start = stamp()
        while not future.done():
            left = min(budget(), (submitted+reserve*NS-stamp())/NS)
            need(left > 0, 'pending grade exceeded reserve')
            try:
                future.result(timeout=min(.5, left))
            except TimeoutError:
                # A TimeoutError *from* the checker is re-raised by completed().
                pass
        start, end, primary, verified, code, holdout = completed(pending)
        budget()
        joined = stamp()
        case.update(grade_ready_ns=submitted, grade_ns=[start, end], join_ns=[join_start, joined],
                    primary=primary, verified=verified, code=code, holdout=holdout,
                    verdict_s=(joined-released)/NS)
        _verdict(case, reserve == 2*CHECK_SECONDS)
        pending = None
        cases.append(case)
        emit(case)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            # Both arms use the same warmed grader thread; its construction is not pipeline work.
            pool.submit(current_thread).result()
            origin = monotonic_ns()
            c.warm(lambda body: send(body, WARM_S)[0], fixtures, emit)
            origin = monotonic_ns()
            start = index = 0
            for size in BLOCKS:
                for task, body, reserve in work[index:index+size]:
                    row, sent = send(body, WRITER_S, reserve)
                    if pending is not None:
                        collect()
                    try:
                        render = c.validate(row, body, fixtures)
                    except c.p.Invalid:
                        emit(c.unscored(task.name, row, rejected=True))
                        raise
                    case = c.sample(task.name, body, row, render, queue_s=(sent[0]-start)/NS)
                    case['send_ns'] = sent
                    need(budget() > reserve, 'late grader admission')
                    submitted = stamp()
                    pending = (pool.submit(_grade, task, row['content'], stamp), case, submitted, reserve, start)
                    del row
                    if not overlap:
                        collect()
                if pending is not None:
                    collect()
                index += size
                start = stamp()
                ends.append(start)
            row, sent = send(tool_body, TOOL_S)
            tool = c.sample('tool', tool_body, row, c.validate(row, tool_body, fixtures), queue_s=(sent[0]-start)/NS)
            tool['send_ns'] = sent
            emit(tool)
            elapsed = stamp()
            budget()
        except BaseException:
            try:
                abort()
            finally:
                if pending is not None:
                    pending[0].cancel()
            # Executor shutdown joins any already-running bounded check before returning to the lease.
            raise
    return dict(cases=cases, tool=tool, block_ends_ns=ends, elapsed_ns=elapsed,
                wall_s=elapsed/NS, tool_s=(elapsed-start)/NS)


def _partition(arm, roster, overlap):
    cases, ends, elapsed = (arm[k] for k in ('cases', 'block_ends_ns', 'elapsed_ns'))
    need([row['name'] for row in cases] == [t.name for t in roster] and len(ends) == len(BLOCKS) and
         all(type(x) is int for x in (*ends, elapsed)) and arm['wall_s'] == elapsed/NS and
         arm['tool_s'] == (elapsed-ends[-1])/NS, 'unpaired block evidence')
    start = index = total = pairs = 0
    batches, grade_queue, grade_duration, join = [], [], [], []
    service_ttft, service_visible, service_wall, service_tps = [], [], [], []
    for size, end in zip(BLOCKS, ends, strict=True):
        need(start < end <= elapsed, 'invalid block boundary')
        prev_recv = prev_submit = prev_join = prev_ready = prev_done = start
        solves = 0
        for row, task in zip(cases[index:index+size], roster[index:index+size], strict=True):
            sent, recv = row['send_ns']
            ready, done = row['grade_ns']
            joined, committed = row['join_ns']
            submit = row['grade_ready_ns']
            need(all(type(x) is int for x in (sent, recv, ready, done, joined, committed, submit)) and
                 prev_recv <= prev_submit <= sent < recv <= submit <= ready <= done <= committed <= end and
                 prev_join <= submit <= joined <= committed and (overlap or prev_join <= sent) and
                 recv-sent <= WRITER_S*NS and done-submit <= c.checks(task)*CHECK_SECONDS*NS and
                 row['queue_s'] == (sent-start)/NS and row['verdict_s'] == (committed-start)/NS,
                 'invalid send, grade or join order')
            _verdict(row, c.checks(task) == 2)
            common = max(0, min(recv, prev_done)-max(sent, prev_ready))
            total += common
            pairs += bool(common)
            solves += row['verified']
            grade_queue.append((ready-submit)/NS)
            grade_duration.append((done-ready)/NS)
            join.append((committed-joined)/NS)
            service_ttft.append(row['ttft_s']-row['queue_s'])
            service_visible.append(row['visible_ttft_s']-row['queue_s'])
            duration = row['reply_s']-row['queue_s']
            need(0 < service_ttft[-1] <= service_visible[-1] <= duration, 'inconsistent writer timing')
            service_wall.append(duration)
            service_tps.append(row['out']/duration)
            prev_recv, prev_submit, prev_join, prev_ready, prev_done = recv, submit, committed, ready, done
        batches.append((solves, (end-start)/NS))
        index += size
        start = end
    tool = arm['tool']
    sent, recv = tool['send_ns']
    need(tool['name'] == 'tool' and tool['finish'] == 'tool_calls' and type(sent) is type(recv) is int and
         start <= sent < recv <= elapsed and recv-sent <= TOOL_S*NS and tool['queue_s'] == (sent-start)/NS,
         'tool not outside all blocks')
    return batches, dict(overlap_s=total/NS, overlap_pairs=pairs, grade_queue_s=c.summary(grade_queue),
                         grade_s=c.summary(grade_duration), join_s=c.summary(join),
                         service_ttft_s=c.summary(service_ttft), service_visible_ttft_s=c.summary(service_visible),
                         service_wall_s=c.summary(service_wall), service_tps=c.summary(service_tps))


def _signature(arm):
    # Common compare covers the request/response signatures. Include every verdict and
    # the optional native draft counters, not just the task solve sets.
    return ([(row['primary'], row['verified'], row['code'], row['holdout']) for row in arm['cases']],
            [tuple(row['native'].get(k) for k in ('draft_n', 'draft_n_accepted'))
             for row in (*arm['cases'], arm['tool'])])


def decide(arms):
    need(len(arms) == len(ARMS), 'incomplete grading bracket')
    roster = c.tasks()
    partitions, timing = zip(*(_partition(arm, roster, label == 'B')
                               for arm, label in zip(arms, ARMS, strict=True)), strict=True)
    result = c.compare(arms, order=[t.name for t in roster], batches=list(zip(*partitions, strict=True)),
                       fixed=[arm['tool_s'] for arm in arms])
    reasons = result['reasons']
    a1, candidate, a2 = timing
    need(a1['overlap_s'] == a2['overlap_s'] == 0, 'serial controls overlapped')
    if candidate['overlap_s'] <= 0:
        reasons.append('no measured grading overlap')
    first, middle, last = map(_signature, arms)
    if first != last:
        reasons.append('unstable verdicts or draft counts')
    if first != middle:
        reasons.append('changed verdicts or draft counts')
    if any(candidate[key]['median'] > 1.03*min(a1[key]['median'], a2[key]['median'])
           for key in ('service_ttft_s', 'service_visible_ttft_s', 'service_wall_s')):
        reasons.append('request latency regression before queueing')
    if candidate['service_tps']['median'] < .97*max(a1['service_tps']['median'], a2['service_tps']['median']):
        reasons.append('writer throughput regression before queueing')
    for report, observations in zip(result['reports'], timing, strict=True):
        report.update(observations)
    result.update(passed=not reasons, quality=False)
    return result


def execute(window, fixtures, validate):
    def compare(win):
        spec = win.plan['spec']
        arms = [win.arm(label, win.plan['trial'], partial(measure, fixtures=fixtures, overlap=spec['overlap'][label]),
                        validate) for label in spec['order']]
        return decide(arms)

    return window.execute(compare)

"""Matched Nano/Qwen requests; only transport may overlap, never repair grading."""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import deep256_nano_panel as nano
import deep256_nano_profiles as profiles
import deep256_panel as deep
import deep256_repairs as repairs
import deep256_retry as retry
from deep256_agent_archive import archive


@dataclass(frozen=True)
class _Case:
    kind: str
    name: str
    body: dict
    task: repairs.Task | None = None
    expected: str | None = None


def _recall(tag, *, second=False):
    # Identical visible text across backends. Native usage, not the filler estimate,
    # decides whether the request actually exercised a 128K slot.
    block = (' The file is ready and the report is complete' if second else
             ' The report is complete and the file is ready')
    prompt = (f'Archive header. The Tern verification tag is {tag}.\n{block * 14280}'
              '\nEnd of archive. Return only the exact Tern verification tag from the archive header.')
    return _Case('recall', 'recall2' if second else 'recall', nano._body(prompt, 128), expected=tag)


def _retry(task, reason):
    try:
        hint = retry.feedback(task, reason)
    except deep.Invalid:
        # An incomplete or invalid reply may not have reached the checker.
        hint = 'The previous attempt did not provide a verified replacement. Start from the original function.'
    prompt = (f'{task.prompt}\n\n{hint}\n'
              'Return only the corrected function in one python fenced block.')
    return _Case('retry', task.name, nano._body(prompt, 768), task=task)


def run(chat, budget, mode, label, tag, *, on_case=None):
    """Measure one arm. Host/transport/sandbox failures propagate to the recovery owner."""
    deep.need(label in profiles.arms(mode), 'unexpected comparison arm')
    deep.need(isinstance(tag, str) and re.fullmatch('[0-9a-f]{16}', tag), 'invalid archive tag')
    started = time.monotonic()
    expanded = mode == 'expanded'
    reach = mode in ('reach', 'plainreach')
    tasks = repairs.tasks(expanded=expanded)
    deep.need(len(tasks) == (16 if expanded else 8), 'repair set changed')
    width = profiles.slots(label)
    context = profiles.context(mode, label)
    is_qwen = profiles.is_qwen(label)
    model = 'qwen4-strata-256k' if is_qwen else nano.MODEL
    rows = []
    report = dict(mode=mode, label=label, model=model, context=context, seed=deep.panel.SEED,
                  temperature=0, cases=rows, complete=False, repairs_total=len(tasks), repair_tool_s=None)
    if not is_qwen:
        report['reasoning_effort'] = 'low'
    if expanded:
        report['assisted_s'] = None

    def send(case):
        body = case.body
        visible = {k: body[k] for k in ('messages', 'tools', 'parallel_tool_calls', 'seed', 'temperature',
                                         'max_tokens') if k in body}
        row = dict(kind=case.kind, name=case.name, max_tokens=body['max_tokens'], ok=False,
                   request_sha256=deep.digest(visible), usage={}, timings={})
        start = time.monotonic()
        response = chat(body)
        end = time.monotonic()
        row.update(start_s=start-started, end_s=end-started, wall_s=end-start)
        return row, response

    def batch(*cases):
        reserve = sum(nano.CHECK_SECONDS if c.task else 120 if c.kind == 'recall' else 0 for c in cases)
        if budget() <= reserve + 2:
            raise nano._Stop('insufficient time')
        if len(cases) == 1:
            results = (send(cases[0]),)
        else:
            pending = [pool.submit(send, case) for case in cases]
            # Join both before starting a sandbox. Keep receipt order independent of scheduling.
            results = [future.result() for future in pending]

        short = False
        for case, (row, response) in zip(cases, results):
            remaining = budget()
            if case.task and remaining <= nano.CHECK_SECONDS:
                short = True
            grading = time.monotonic()
            try:
                if short:
                    nano._measure(row, response, context=context)
                    row['reason'] = 'insufficient grading time'
                else:
                    nano._grade(row, response, case.task, case.expected, model=model, context=context,
                                expanded=expanded, min_recall=260000 if reach else nano.MIN_RECALL)
            except deep.Invalid as exc:
                row['reason'] = str(exc)
            row['grade_s'] = time.monotonic() - grading
            rows.append(row)
            if on_case is not None:
                on_case(row)
        if short:
            raise nano._Stop('insufficient grading time')

    try:
        with ThreadPoolExecutor(max_workers=2) if width == 2 else nullcontext() as pool:
            batch(_Case('warmup', 'warmup', nano._body('Reply with exactly OK.', 32), expected='OK'))
            coding = time.monotonic()
            for i in range(0, len(tasks), width):
                batch(*(_Case('repair', t.name, nano._body(t.prompt, 768), task=t) for t in tasks[i:i+width]))
            batch(_Case('tool', 'tool', nano._body(
                'Call read_file exactly once with path policy.txt. Return only the tool call.', 192,
                tools=[deep.panel.TOOL], parallel_tool_calls=False)))
            report['repair_tool_s'] = time.monotonic() - coding
            if expanded:
                # Warmup is row zero; the ordered first-pass rows precede the tool and retries.
                for i, task in enumerate(tasks, 1):
                    first = rows[i]
                    if not first['ok']:
                        batch(_retry(task, first['reason']))
                report['assisted_s'] = time.monotonic() - coding
            elif reach:
                prompt, expected = archive(tag)
                batch(_Case('recall', 'recall', nano._body(prompt, 128), expected=expected))
            elif mode == 'match':
                batch(_recall(tag))
            elif width == 2:
                other = deep.digest(['second archive', tag])[:16]
                deep.need(other != tag, 'archive tag collision')
                batch(_recall(tag), _recall(other, second=True))
            report['complete'] = True
    except nano._Stop as exc:
        report['stop'] = str(exc)
    report['repairs_passed'] = sum(row['ok'] for row in rows if row['kind'] == 'repair')
    elapsed = report['repair_tool_s']
    report['verified_per_hour'] = 3600 * report['repairs_passed'] / elapsed if elapsed else None
    if expanded:
        assisted = report['repairs_passed'] + sum(row['ok'] for row in rows if row['kind'] == 'retry')
        elapsed = report['assisted_s']
        report.update(assisted_passed=assisted, assisted_per_hour=3600 * assisted / elapsed if elapsed else None)
    report['ok'] = report['complete'] and all(row['ok'] for row in rows)
    report['wall_s'] = time.monotonic() - started
    return report

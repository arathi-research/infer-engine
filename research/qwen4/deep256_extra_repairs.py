"""Additional source mutations and independent expected outcomes for the repair panel."""
from deep256_repairs import _Spec


def _prefix_cases():
    def request(content, **options):
        return dict(messages=[dict(role='system', content=content), dict(role='user', content='next')], **options)

    def text(s):
        return dict(type='text', text=s)

    full = request('a' * 1024, stream=True)
    parts = request([text('界' * 512), dict(type='image', text='ignored'), text('é' * 512)])
    short = request([text('界' * 512), text('é' * 511), text(123), None, dict(type='image', text='x')])
    disabled = [dict(full, cache_prompt=False), dict(full, strata_checkpoint=False), dict(full, strata_prefix=None)]
    return (([None], None), ([{}], {}), ([request('é' * 1023)], request('é' * 1023)),
            ([full], dict(full, strata_prefix=dict(messages=1))), ([short], short),
            ([parts], dict(parts, strata_prefix=dict(messages=1))),
            *[([req], req) for req in disabled],
            *[([dict(messages=msgs)], dict(messages=msgs)) for msgs in (
                full['messages'][:1], list(reversed(full['messages'])), [None, full['messages'][0]])])


def _status_cases():
    empty = dict(actual_preset=None, picker_busy=None, switch_error_present=None, locks_free=None,
                 boot_unchanged=None, owned_work_drained=None, observer_stopped=None, restored=None,
                 first_guard_failure=None, reason=None)
    idle = dict(actual_preset='trial', picker_busy=False, switch_error_present=False)
    restored = dict(idle, restored=True, locks_free=True, boot_unchanged=True, observer_stopped=True,
                    owned_work_drained=True)
    proof = dict(answer='7', detail='not part of status')
    return (([{}], dict(empty, picker_status_observed=False, picker_idle=None, picker_available=None)),
            ([dict(restored, actual_preset=None, verified_answer=proof)],
             dict(empty, **restored, picker_status_observed=False, picker_idle=None, picker_available=None)
             | dict(actual_preset=None)),
            ([dict(idle, picker_busy=True, reason='busy')],
             dict(empty, **idle, reason='busy', picker_status_observed=True, picker_idle=False, picker_available=False)
             | dict(picker_busy=True)),
            ([dict(idle, switch_error_present=True)],
             dict(empty, **idle, picker_status_observed=True, picker_idle=False, picker_available=False)
             | dict(switch_error_present=True)),
            ([dict(actual_preset='trial')], dict(empty, actual_preset='trial', picker_status_observed=True,
                                                picker_idle=False, picker_available=False)),
            ([dict(idle, verified_answer=proof)], dict(empty, **idle, picker_status_observed=True,
                                                       picker_idle=True, picker_available=None)),
            ([dict(restored, verified_answer=dict(answer=7))], dict(empty, **restored, picker_status_observed=True,
                                                                    picker_idle=True, picker_available=None)),
            ([dict(restored, verified_answer=proof)], dict(empty, **restored, picker_status_observed=True,
                                                           picker_idle=True, picker_available=True)))


def _behavior_cases():
    def args(gain=.2, noise=.1, primary=True, secondary=True, rows=None):
        if rows is None:
            rows = [ok, ok, ok]
        return [dict(primary='rate', rows=[dict(summary=s) for s in rows], metrics=dict(
            rate=dict(worst_gain=gain, noise=noise, secondary_ok=primary),
            latency=dict(worst_gain=.5, noise=.01, secondary_ok=secondary)))]

    ok = dict(correct=True, semantic_fingerprints={'code': 'a', 'text': 'b'})
    return (([None], False), (args(), True), (args(.01, 0), False), (args(.011, 0), True),
            (args(.2, .2), False), (args(.1, .2), False), (args(primary=False), False),
            (args(secondary=False), False), (args(rows=[ok, ok]), False),
            (args(rows=[ok, dict(ok, correct=False), ok]), False),
            (args(rows=[ok, ok, dict(ok, semantic_fingerprints={'code': 'a', 'text': 'c'})]), False))


def _tool_cases():
    def args(*tools, checks=()):
        return [dict(tools=list(tools), checks=dict.fromkeys(checks, {}))]

    def schema(name, description, fields, required):
        params = dict(type='object', properties=fields, required=required, additionalProperties=False)
        return dict(type='function', function=dict(name=name, description=description, parameters=params))

    path = dict(type='string', minLength=1, description='Nonempty fixture-relative file path. Absolute paths, '
                'backslashes, empty path components, and "." or ".." components are forbidden.')
    directory = dict(type='string', minLength=1, description='Nonempty fixture-relative directory path. Use "." '
                     'for the fixture root; an empty string is invalid. Absolute paths, backslashes, empty path '
                     'components, and "." or ".." components are forbidden except for the root ".".')
    line = dict(type='integer', minimum=1)
    listing = schema('list_files', 'List confined fixture files.', dict(path=directory), ['path'])
    read = schema('read_file', 'Read at most 200 lines and 16 KiB.', dict(path=path, start_line=line, end_line=line),
                  ['path', 'start_line', 'end_line'])
    replace = schema('replace_text', 'Replace exactly one literal match in a permitted file.',
                     dict(path=path, old=dict(type='string', minLength=1), new=dict(type='string')),
                     ['path', 'old', 'new'])
    check = lambda names: schema('run_check', 'Run a fixed trusted check in OS isolation.',
                                 dict(name=dict(type='string', enum=names)), ['name'])
    return ((args(), []), (args('run_check'), [check([])]), (args('read_file'), [read]),
            (args('replace_text', 'list_files', 'run_check', 'read_file', checks=('unit', 'lint')),
             [replace, listing, check(['lint', 'unit']), read]),
            (args('run_check', 'read_file', 'run_check', checks=('single',)),
             [check(['single']), read, check(['single'])]),
            (args('list_files', 'remove'), ValueError('unknown fixture tool: remove')))


def _slot_cases():
    def args(*windows, ids=(0, 1), pids=(7, 8), grants=(21, 22), start=10, end=20, count=2):
        proof = dict(processing_ids=list(ids), covering_worker_pids=list(pids), start_ns=start, end_ns=end)
        if grants is not None:
            proof['covering_grant_ids'] = list(grants)
        return [dict(slot_proof=proof, max_processing_slots=count, windows=list(windows))]

    def window(pid, grant, start, end):
        return dict(pid=pid, grant_id=grant, request_start_ns=start, transport_end_ns=end, open_ns=1, close_ns=40)

    a, b, c = window(7, 21, 10, 20), window(8, 22, 5, 25), window(9, 23, 8, 22)
    three = dict(ids=(0, 2, 4), pids=(9, 7, 8), grants=(21, 23, 22), count=3)
    return (([{}], False), (args(a, b), True), (args(c, b, a, **three), True),
            (args(a, b, ids=(0, 0)), False), (args(a, b, ids=(0, True)), False),
            (args(a, b, pids=(7, 7)), False), (args(a, b, count=3), False),
            (args(a, b, grants=(21, 23)), False), (args(a, b, c), False),
            (args(a, b, window(9, 23, 20, 30)), False), (args(a, b, window(9, 23, 1, 10)), False),
            (args(a, b, window(7, 21, 11, 18)), False), (args(a, b, window(9, 23, 21, 30)), True),
            (args(a, b, window(9, True, 21, 30)), False), (args(a, b, start=20), True),
            (args(a, b, start=21), False), (args(a, b, grants=None), True),
            (args(a, b, dict(c, open_ns=20), grants=None), False),
            (args(a, dict(b, close_ns=19), grants=None), False))


def _row(arm, warm, passed=True, correct=True):
    return dict(arm=arm, status='measured', selection_verified=True, warm_s=warm, guard=dict(valid=True),
                tasks=['code'], jobs=dict(code=dict(passed=passed, files_correct=correct)),
                overlap_check_writer=[], overlap_adviser_writer=[])


def _batch_cases():
    def report(measured, planned, solves, correct, slots, checks, advisers, warm, per_solve):
        return dict(eligible_batches=measured, planned_batches=planned, verified_solves=solves, files_correct=correct,
                    observed_processing_slots=slots, batches_with_check_writer_overlap=checks,
                    batches_with_adviser_writer_overlap=advisers, median_warm_s=warm,
                    seconds_per_verified_solution=per_solve)

    a = dict(_row('A', 5), guard=dict(valid=True, slot_samples=2, max_processing_slots=2),
             overlap_check_writer=[{}, {}])
    b = dict(_row('A', 8, False), guard=dict(valid=True, slot_samples=0, max_processing_slots=3),
             overlap_adviser_writer=[{}])
    bad = dict(a, selection_verified=1)
    c = _row('B', 7, False, False)
    invalid = report(0, 1, 0, 0, None, 0, 0, None, None)
    return (([[]], {}), ([[bad]], {'A': invalid}), ([[_row('A', 0)]], {'A': invalid}),
            ([[a, b]], {'A': report(2, 2, 1, 2, 2, 1, 1, 6.5, 13.0)}),
            ([[a, c, bad]], dict(A=report(1, 2, 1, 1, 2, 1, 0, None, None),
                                 B=report(1, 1, 0, 0, None, 0, 0, 7, None))),
            ([[a, dict(b, status='skipped'), b]], {'A': report(2, 3, 1, 2, 2, 1, 1, None, None)}))


def _contrast_cases():
    def sample(arm, seed, warm, blocked):
        span = dict(start_ns=10**9, end_ns=10**9 + round(blocked * 1e9))
        return dict(_row(arm, warm), seed=seed, start=1, end=1 + warm, guard=dict(valid=True, grant_deferrals=[span]))

    a = sample('A', 1, 10, 1)
    b = sample('B', 1, 9, 0)
    pair = dict(seed=1, A=10, B=9)
    one = dict(complete=True, lost=[], solves=1, control_solves=1, faster_seeds=1, paired_ratios=[.9],
               median_ratio=.9, median_seconds_saved=1, beats=False, pairs=[pair], total_warm_s=dict(A=10, B=9),
               relative_total_change=.9-1, median_blocked_wall_fraction=dict(A=.1, B=0.0),
               instrumentation_sensitive=True)
    rows = [a, sample('B', 2, 22, 0), sample('A', 3, 10, 0), b, sample('B', 3, 8, 4), sample('A', 2, 20, 4)]
    many = dict(one, solves=3, control_solves=3, faster_seeds=2, paired_ratios=[.8, .9, 1.1], beats=True,
                pairs=[dict(seed=3, A=10, B=8), pair, dict(seed=2, A=20, B=22)],
                total_warm_s=dict(A=40, B=39), relative_total_change=39/40-1)
    return (([[a, b], 'B', 'A', [1]], one), ([rows, 'B', 'A', [3, 1, 2]], many),
            ([[sample('A', 1, 10, .5), b], 'B', 'A', [1]],
             dict(one, median_blocked_wall_fraction=dict(A=.05, B=0.0), instrumentation_sensitive=False)),
            ([[a, sample('B', 1, 9, 4.5)], 'B', 'A', [1]], dict(one, median_blocked_wall_fraction=dict(A=.1, B=.5))),
            ([[sample('A', 1, 10, -1), b], 'B', 'A', [1]], ValueError('invalid fence deferral')))


def _writer_cases():
    def job(start, delay, passed, intervals):
        return dict(start=start, metrics=dict(first_writer_content_s=delay, permit_wait_s=dict(gpu=1, check=2)),
                    passed=passed, files_correct=True, worker_cpu_s=2,
                    intervals=[dict(kind=k, start=a, end=b) for k, a, b in intervals])

    def batch(seed, **jobs):
        return dict(seed=seed, start=10, end=20, warm_s=10, jobs=jobs, preparation_to_verdict_s=12,
                    selection=dict(selection_to_answer_s=3), guard=dict(resources={}, grant_deferrals=[]))

    a = batch(1, slow=job(15, .5, True, [('writer', 15, 17), ('check', 17, 18)]),
              fast=job(11, 2, False, [('writer', 11, 15), ('file', 15, 17)]))
    b = batch(2, missing=job(12, None, False, [('judge', 13, 14)]))
    c = batch(3, instant=job(10, 0, True, []))
    first = dict(seed=1, warm_s=10, preparation_to_verdict_s=12, first_writer_content_s=3,
                 time_to_warm_answer_s=3, observed_processing_ids=None, blocked_wall_fraction=0.0, resources={},
                 interval_seconds=dict(writer=6, file=2, check=1, judge=0), worker_cpu_seconds=4,
                 permit_wait_seconds=dict(gpu=2, check=4))
    missing = dict(first, seed=2, first_writer_content_s=None, interval_seconds=dict(writer=0, file=0, check=0, judge=1),
                   worker_cpu_seconds=2, permit_wait_seconds=dict(gpu=1, check=2))
    instant = dict(missing, seed=3, first_writer_content_s=0, interval_seconds=dict(writer=0, file=0, check=0, judge=0))
    empty = dict(verified_solves=0, files_correct=0, valid_instances=0, planned_instances=4, eligible_batches=0,
                 median_warm_s=None, seconds_per_verified_solve=None, median_time_to_first_writer_content_s=None,
                 batches=[])
    return (([[], 4], empty), ([[b], 4], dict(empty, files_correct=1, valid_instances=1, eligible_batches=1,
                                              median_warm_s=10, batches=[missing])),
            ([[a], 4], dict(empty, verified_solves=1, files_correct=2, valid_instances=2, eligible_batches=1,
                            median_warm_s=10, seconds_per_verified_solve=10.0, median_time_to_first_writer_content_s=3,
                            batches=[first])),
            ([[b, c, a], 4], dict(empty, verified_solves=2, files_correct=4, valid_instances=4, eligible_batches=3,
                                  median_warm_s=10, seconds_per_verified_solve=15.0,
                                  median_time_to_first_writer_content_s=1.5, batches=[missing, instant, first])))


_SCORE = 'scripts/coding_cpu_score.py'
SPECS = (
    _Spec('system-prefix', 'scripts/picker_local_native.py', '_maybe_inject_strata_prefix',
          "len(part.get('text', ''))", "len(part.get('text', '').encode())",
          'Only propose a one-message prefix for a leading system message followed by more messages. Require at '
          'least 1024 characters, not bytes, summed across valid text parts or counted in a plain string. Ignore '
          'malformed parts. Preserve explicit prefix keys and false cache or checkpoint opt-outs.', _prefix_cases()),
    _Spec('picker-availability', 'scripts/bench-coding-cpu.py', 'actual_status',
          "False if status['picker_idle'] is False", "False if not status['picker_idle']",
          'Preserve the cleanup field projection. Without an observed preset both idle and available are unknown '
          '(None). Otherwise idle needs both busy and error explicitly false. Non-idle means unavailable; idle '
          'means available only with confirmed restoration and the expected string answer, otherwise unknown.',
          _status_cases()),
    _Spec('behavioral-gate', 'research/qwen4/run_phase1a.py', 'behavioral_pass', 'for v in m.values()',
          'for v in m.values() if v != gain',
          'Require semantic_ok(decision), which checks three correct summaries with matching semantic fingerprints. '
          'The designated primary gain must strictly exceed noise and one percent. Every metric, including the '
          'primary, must also pass its secondary bound. Return a bool.', _behavior_cases(), ('semantic_ok',)),
    _Spec('tool-contracts', 'scripts/eval-quality.py', 'tool_schemas', "'required': list(fields)",
          "'required': sorted(fields)",
          'Keep the shown schema definitions, descriptions and strict object shape. Emit tools in requested order '
          'including repeats. Require all properties in declaration order. Sort only the check-name enum. Preserve '
          'the ValueError diagnostic for an unknown tool.', _tool_cases()),
    _Spec('slot-coverage', _SCORE, '_parallel_slots',
          "w['request_start_ns'] <= end and start <= w['transport_end_ns']",
          "w['request_start_ns'] <= start and end <= w['transport_end_ns']",
          'Preserve slot counts, uniqueness, integer validation and legacy window rules. With grant IDs, validate '
          'all transport endpoints and grant IDs. Every transport touching the closed sample interval, even at '
          'one endpoint, must cover the entire sample. Match the exact worker and grant sets.', _slot_cases()),
    _Spec('batch-completeness', _SCORE, 'summary', 'if complete and n else None', 'if n else None',
          'Group by arm. Use eligible(row) to count measured batches, solves, correct files, sampled slot maxima '
          'and batches with overlap. Keep partial counts, but report neither timing statistic unless every planned '
          'batch in that arm is eligible. Seconds per solution also needs a solve. median is available.',
          _batch_cases(), ('eligible',)),
    _Spec('blocked-contrast', _SCORE, '_contrast', 'abs(blocked[arm]-blocked[base])', 'blocked[arm]-blocked[base]',
          'Extend compare(rows, arm, base, seeds) without changing its fields. Preserve seed order for pairs, use '
          'total warm seconds for relative change and take the median of blocked_fraction(row) per arm. Flag a '
          'difference strictly over five percentage points in either direction. Propagate deferral errors.',
          _contrast_cases(), ('eligible', 'compare', '_require', 'blocked_fraction')),
    _Spec('first-writer-latency', _SCORE, '_qualified_summary',
          "j['start'] - r['start'] + j['metrics']['first_writer_content_s']", "j['metrics']['first_writer_content_s']",
          'Writer delays are relative to each job start. Report the earliest content per batch measured from batch '
          'start, then the median across batches with a reading. Ignore missing readings but retain zero; use None '
          'if none exist. Keep batch order, all counts, timings and resource summaries. median and '
          'blocked_fraction(row) are provided.', _writer_cases(), ('_require', 'blocked_fraction')),
)

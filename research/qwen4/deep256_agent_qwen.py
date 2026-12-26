"""Private stock Qwen arm of the matched single-agent panel."""
import signal
import time

import deep256_nano_profiles as profiles
import deep256_panel as deep
import deep256_traces as traces


def _request(body):
    # Monitor.chat supplies the authenticated model, stream and usage options.
    request = dict(messages=body['messages'], max_tokens=body['max_tokens'], temperature=body['temperature'],
                   seed=body['seed'], chat_template_kwargs={'enable_thinking': False},
                   strata_checkpoint=False, cache_prompt=False)
    for key in ('tools', 'parallel_tool_calls'):
        if key in body:
            request[key] = body[key]
    return request


def _response(row, model):
    # sse() validates the stream identity, native counts and single tool call,
    # but also accepts the public alias. This arm must be the private backend.
    deep.need(row['model'] == model, 'wrong private Qwen model')
    message = dict(role='assistant', content=row['content'], reasoning_content=row['reasoning'])
    if row['call_id']:
        message['tool_calls'] = [dict(id=row['call_id'], type='function',
                                      function=dict(name=row['tool_name'], arguments=row['tool_args']))]
    return dict(model=row['model'], usage=row['usage'], timings=row['timings'],
                choices=[dict(message=message, finish_reason=row['finish'])])


def _stream(mon, key, request, budget):
    # The stock synchronous client owns its socket. A main-thread alarm also
    # interrupts a blocked read, without replacing the client's SSE decoder.
    def tick(*_):
        signal.setitimer(signal.ITIMER_REAL, min(.5, budget()))

    deep.need(signal.getitimer(signal.ITIMER_REAL) == (0, 0), 'request timer already in use')
    previous = signal.signal(signal.SIGALRM, tick)
    try:
        tick()
        row = mon.chat(key, request)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    budget()
    return row


def _workers(samples, owner, pid):
    import deep256_nano_guard as nano

    # Include startup and the last monitor tick before private_trial released
    # the unit. Startup samples can precede binding and GPU initialization.
    seen = False
    for sample in samples:
        if not seen and 'cg' not in sample and 'pids' not in sample:
            continue
        nano.worker(sample['cg'], owner)
        if seen or sample['pids']:
            deep.need(sample['pids'] == [pid], 'lost or foreign Qwen worker')
            seen = True
    deep.need(seen, 'missing Qwen monitor evidence')


def _slot(rows, context):
    deep.need(len(rows) == 1 and type(rows[0]['id']) is int and rows[0]['id'] == 0
              and type(rows[0]['n_ctx']) is int and rows[0]['n_ctx'] == context, 'wrong Qwen slot context')


def measure(work, plan, deadline, host, mode, label, tag):
    import deep256_host as h
    import deep256_agent_panel as panel
    import deep256_nano_guard as nano
    from run_deep256_repairs import budget as check_budget

    h.need((mode, label) == ('match', 'qwen') or
           (mode in profiles.MODES67 and profiles.is_qwen(label) and label in profiles.arms(mode)),
           'unexpected Qwen arm')
    context = profiles.context(mode, label)
    host.check()
    check_budget(deadline)
    work.mkdir()
    with h.private_trial(work, plan['cfg'], plan['binary']) as (mon, key, startup):
        owner = mon.owner

        def budget(phase=None):
            host.check()
            mon.check()
            check_budget(deadline)
            # Current swap alone misses a swap-out followed by a swap-in.
            cg = h.hr.group_stat(owner['group'], owner['invocation'], local_sandbox=True)
            if phase:
                h.append(work/'worker.jsonl', phase=phase, end_ns=time.monotonic_ns(), cg=cg)
            nano.worker(cg, owner)
            remaining = deadline - h.now()
            h.need(remaining > 0, 'Qwen panel deadline')
            return remaining

        def check_slot():
            # Like wait_loaded(), exclude our authenticated probe from the
            # monitor's unrelated-client inventory without changing SSE transport.
            with mon.lock:
                h.clients()
                rows = h.request(8080, '/slots', key, timeout=min(6, budget()))
            budget()
            _slot(rows, context)

        def chat(body):
            row = _stream(mon, key, _request(body), budget)
            response = _response(row, h.MODEL)
            # Client SSE diagnostics only; never substitute these for panel wall time.
            h.append(work/'ttft.jsonl', ttft_s=row['ttft_s'], visible_ttft_s=row['visible_ttft_s'])
            return response

        budget('ready')
        check_slot()
        result = panel.run(chat, budget, mode, label, tag, on_case=lambda row: h.append(work/'cases.jsonl', **row))
        h.save(work/'panel.json', result)
        # private_trial still waits for the SSE slot to drain before release.
        check_slot()
        budget('panel_end')

    host.check()
    check_budget(deadline)
    h.need(traces.released(work), 'missing Qwen release evidence')
    effective = h.guard.load(work/'effective.json')
    h.need(h.guard.load(work/'end.json') == effective, 'Qwen worker changed during panel')
    _workers(traces.rows(work/'resources.jsonl'), owner, effective['pid'])
    safety = h.guard.load(work/'safety.json')
    h.need(safety['error'] is None and safety['gpu_free_min_mib'] >= 1536
           and safety['mem_available_min'] >= 8 << 30 and safety['peak_cgroup_bytes'] > 0, 'unsafe Qwen worker')
    return dict(panel=result, startup_s=startup, n_ctx=context, safety=safety)

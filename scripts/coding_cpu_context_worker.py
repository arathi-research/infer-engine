"""One serial near-boundary retrieval through the measured scheduler, never a coding cell."""
import os
from pathlib import Path
import secrets
import time

import coding_cpu_context as context
import coding_cpu_schedule as schedule
from coding_cpu_guard import IQ, MODELS, need


TASK = 'S128-A'


def run(engine, key, context_job, directory, gate):
    """Entry in the registered spawned worker. Do not persist the large input or stream."""
    if directory.name != TASK:
        raise ValueError('unexpected context task')
    started = time.monotonic()
    with engine.ev.deadline(600):
        payload, report = context_job['payload'], context_job['report']
        opener = engine.primary_opener(gate)
        with gate('gpu'):
            remaining = started + 600 - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('context worker deadline before request')
            try:
                response, events = engine._primary(opener, payload['model'], key, payload['messages'],
                    payload['seed'], payload['max_tokens'], remaining, None, engine._no_tools)
            except engine.ev.EvaluationError as exc:
                # A protocol error can contain arbitrary server-supplied event text.
                raise RuntimeError(f'context stream failed: {exc.kind}') from None
        retrieval = context.validate_response(payload, report, response, events)
        need(type(retrieval.get('passed')) is bool, 'retrieval verdict missing')
        return {'task': TASK, 'pid': os.getpid(), 'start': started, 'end': time.monotonic(),
                'intervals': [{'kind': 'retrieval', 'start': response['chat_start'], 'end': response['chat_end']}],
                'retrieval': retrieval}


def measure(root, g, archive_report):
    """Caller owns pinned admission/finish and must not claim a pass without both."""
    from coding_cpu_episode import ev
    root = Path(root)
    row = {'passed': False}
    stamp = time.monotonic()
    try:
        payload = context.prepare_request(archive_report)
        selection = row['selection'] = g.prepare(IQ)
        need(selection['verified'] is True and selection['switched'] is False
             and selection['generation'] == g.original['engine'] and selection['terminal'] == g.entry_terminal
             and selection['warm']['model'] == MODELS[IQ] and selection['warm']['answer'] == '7',
             'context preparation changed the verified entry generation')
        with g.lease():
            try:
                g.begin_batch('C')
                result = schedule.batch('C', 17, (TASK,), root/'probe', {TASK: secrets.token_hex(8)}, g,
                                        context_job={'report': archive_report, 'payload': payload})
                row['retrieval'] = result['jobs'][TASK]['retrieval']
                row['preparation_to_verdict_s'] = result['end'] - stamp
            finally:
                if g.batch is not None:
                    row['guard'] = g.end_batch()
            receipt = row['guard']
            need(receipt['valid'] is True and receipt['invocation'] == selection['generation']['invocation']
                 and receipt['terminal'] == selection['terminal'] and receipt['actual_primary_requests'] == 1
                 and receipt['native_counter']['delta'] == 1 and len(receipt['windows']) == 1,
                 receipt.get('error') or 'context generation count or identity not established')
            g.check()
        row['passed'] = row['retrieval']['passed']
        return row
    except (Exception, KeyboardInterrupt) as ex:
        row['failure'] = f'{type(ex).__name__}: {ex}'
        raise
    finally:
        ev.private_write(root/'context-measurement.json', row)

#!/usr/bin/env python3
"""Run existing evaluator suites; only core receives the approved native v2 controls."""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys
import signal
import time
import uuid

from quality_native_evidence import CONTRACT, INFRASTRUCTURE

def install_deadline_recording(ev):
    """Keep existing timer semantics; record only a real SIGALRM handler firing."""
    scopes = []

    class RecordedDeadline(ev.EvaluationError):
        def __init__(self, proof):
            super().__init__('timeout', 'absolute request/episode deadline exceeded')
            self.deadline_proof = proof

    @contextmanager
    def recorded_deadline(seconds):
        previous = signal.getsignal(signal.SIGALRM)
        old_timer = signal.getitimer(signal.ITIMER_REAL)
        started = time.monotonic()
        delay = max(.001, min(seconds, old_timer[0]) if old_timer[0] else seconds)
        scope = {'budget_s': seconds, 'budget_started_monotonic': started,
                 'budget_deadline_monotonic': started + seconds}
        scopes.append(scope)
        owner = min(scopes, key=lambda item: item['budget_deadline_monotonic'])

        def expired(signum, _frame):
            raise RecordedDeadline({
                'schema_version': 1, 'event_id': uuid.uuid4().hex,
                'origin': 'installed_sigalrm_deadline_handler', 'signal': signum,
                **owner, 'timer_armed_monotonic': started, 'timer_delay_s': delay,
                'fired_monotonic': time.monotonic()})

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, delay)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            scopes.pop()
            remaining = old_timer[0] - (time.monotonic() - started)
            if old_timer[0] and remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, remaining, old_timer[1])

    ev.deadline = recorded_deadline
    return RecordedDeadline



def main():
    spec = importlib.util.spec_from_file_location('_native_final_evaluator', Path(__file__).with_name('native-evaluator.py'))
    ev = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ev
    spec.loader.exec_module(ev)
    ev.CORE_LIMITS = dict(ev.CORE_LIMITS, reasoning_budget_tokens=None, thinking_enabled=True,
                         reasoning_subcap=None, output_budget_includes_reasoning=True,
                         contract_id=CONTRACT, wire_reasoning_budget='0 (disabled; answer_room=false required)')
    original_client, original_runner = ev.Client, ev.Runner
    recorded_deadline = install_deadline_recording(ev)
    adapter_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    original_parse = ev.parse_sse

    def observed_parse(response, start, evidence, *args, **kwargs):
        class ObservedStream:
            def readline(self, *read_args):
                try:
                    line = response.readline(*read_args)
                except recorded_deadline:
                    evidence['deadline_interrupted_read'] = True
                    raise
                if not line:
                    evidence['stream_eof_observed'] = True
                return line

        try:
            return original_parse(ObservedStream(), start, evidence, *args, **kwargs)
        except recorded_deadline:
            raise
        except BaseException as error:
            evidence['parser_failure'] = {'kind': getattr(error, 'kind', type(error).__name__),
                                          'message': str(error)}
            raise

    ev.parse_sse = observed_parse

    class NativeClient(original_client):
        core_contract = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.active_response = None
            open_response = self.opener.open

            def observed_open(*open_args, **open_kwargs):
                response = open_response(*open_args, **open_kwargs)
                self.active_response = response
                return response

            self.opener.open = observed_open

        def post(self, route, payload, timeout, streaming=False, method='POST'):
            core = self.core_contract and route == '/chat/completions' and method == 'POST'
            self.active_response = None
            if core:
                payload = dict(payload)
                if type(payload.get('max_tokens')) is not int or not 1 <= payload['max_tokens'] <= 8192:
                    raise ev.EvaluationError('harness', 'invalid shared output budget')
                payload['chat_template_kwargs'] = dict(payload.get('chat_template_kwargs', {}), enable_thinking=True)
                payload['reasoning_budget_tokens'] = 0
            try:
                result = super().post(route, payload, timeout, streaming=streaming, method=method)
            except recorded_deadline as error:
                if core and self.responses:
                    # super().post has unwound urllib's response context and its
                    # log-finally block. Never fabricate a finish reason or usage.
                    proof = dict(error.deadline_proof, adapter_sha256=adapter_sha,
                                 request_index=len(self.requests) - 1,
                                 request_payload_sha256=hashlib.sha256(ev.encode(payload)).hexdigest(),
                                 cancelled_monotonic=time.monotonic(),
                                 transport_action='client_context_unwound_after_sigalrm')
                    proof['response_closed'] = bool(self.active_response is not None and self.active_response.closed)
                    proof['captured_events_sha256'] = hashlib.sha256(
                        ev.encode(self.responses[-1].get('events', []))).hexdigest()
                    self.responses[-1]['enforced_deadline'] = proof
                raise
            if core:
                count = result.get('usage', {}).get('completion_tokens')
                if type(count) is int and count > payload['max_tokens']:
                    raise ev.EvaluationError('output_limit', 'server exceeded shared response cap')
                self.responses[-1]['validated_terminal_tool_calls'] = (
                    result.get('finish_reason') == 'tool_calls' and bool(result.get('tool_calls'))
                    and type(count) is int and count >= 0)
            return result

    class NativeRunner(original_runner):
        def core(self, task, seed):
            self.client.core_contract = True
            try:
                row = super().core(task, seed)
                if (row.get('failure_kind') == 'protocol' and self.client.responses
                        and self.client.responses[-1].get('validated_terminal_tool_calls') is True):
                    row['failure_kind'] = 'model_tool_contract'
                    row['failure_origin'] = 'tool_dispatch_after_validated_terminal_wire'
                row.update(contract_id=CONTRACT, engine='strata')
                self.store.save(row)
                if row.get('failure_kind') in INFRASTRUCTURE:
                    raise ev.EvaluationError(row['failure_kind'], 'final qualification infrastructure failure')
                return row
            finally:
                self.client.core_contract = False

    ev.Client, ev.Runner = NativeClient, NativeRunner
    return ev.main()


if __name__ == '__main__':
    raise SystemExit(main())

"""One private client, one guarded transient. No app key, general proxy or stored listener."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, ExitStack
from http.client import HTTPConnection
import json
import os
import secrets
import signal
import threading

import native_canary_cases as api
import native_canary_projects as projects
import native_worker


class _Transient:
    """systemd-run owns the pipes. Signals must reach its attested service, not the wrapper."""
    def __init__(self, process, fd):
        self.stdin, self.stdout = process.stdin, process.stdout
        self.poll, self.wait = process.poll, process.wait
        self.fd = fd

    def send_signal(self, sig):
        signal.pidfd_send_signal(self.fd, sig)

    def terminate(self):
        self.send_signal(signal.SIGTERM)

    def kill(self):
        self.send_signal(signal.SIGKILL)


def _observer(module, process):
    # Observe the actual serialized payload and frames, including a cancellation
    # terminal that the HTTP handler does not send to the disconnected client.
    class Observed(module.NativeWorker):
        def __init__(self):
            self.trace = None
            self.submitted = threading.Event()
            super().__init__(process, startup_timeout=45, request_timeout=90)

        def _submit(self, payload, sock, deadline):
            if self.trace is not None:
                raise ValueError('more than one native submission per request')
            request = module.strict_json(payload)
            self.trace = dict(prompt_ids=request['ids'], max_tokens=request['max_tokens'], ids=[])
            super()._submit(payload, sock, deadline)
            self.submitted.set()

        def _frame(self, deadline, sock):
            row = super()._frame(deadline, sock)
            if self.trace is not None:
                if 'id' in row:
                    self.trace['ids'].append(row['id'])
                elif 'finish' in row:
                    self.trace.update(row)
            return row

    return Observed()


def _body(response, decode):
    data = response.read(native_worker.MAX_OUTPUT + 1)
    if len(data) > native_worker.MAX_OUTPUT:
        raise ValueError('oversize HTTP response')
    kind = response.headers.get_content_type()
    if kind == 'application/json':
        return decode(data.decode('utf-8'))
    if kind != 'text/event-stream' or not data.endswith(b'data: [DONE]\n\n'):
        raise ValueError('incomplete canary event stream')
    events = data.split(b'\n\n')[:-2]
    if not events or any(not item.startswith(b'data: ') for item in events):
        raise ValueError('malformed canary event stream')
    return [decode(event[6:].decode('utf-8')) for event in events]


def _exercise(module, process, chat, diagnostic):
    key = secrets.token_urlsafe(32).encode('ascii')
    worker = _observer(module, process)
    server = module.serve(worker, chat, key)
    thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
    thread.start()

    def request(method, path, body, auth):
        headers = {'Content-Type': 'application/json'}
        if auth != 'missing':
            headers['Authorization'] = b'Bearer ' + (key if auth == 'valid' else b'invalid')
        with closing(HTTPConnection(*server.server_address, timeout=100)) as client:
            client.request(method, path, body, headers)
            response = client.getresponse()
            # Connection: close transfers socket ownership to the response.
            if not response.will_close:
                response.close()
                raise ValueError('unbounded canary connection')
            return response

    def exchange(body, *, path='/v1/chat/completions', auth='valid', method='POST', cancel=False):
        wire = module._json(body) if isinstance(body, dict) else body
        if worker.closed or worker.lock.locked() or worker.buffer:
            raise ValueError('worker did not drain before next request')
        worker.trace = None
        worker.submitted.clear()
        with request(method, path, wire, auth) as response:
            if cancel:
                if (response.status != 200 or response.headers.get_content_type() != 'text/event-stream' or
                        not worker.submitted.wait(5)):
                    raise ValueError('missing active canary submission')
                with request(method, path, b'{}', auth) as busy:
                    result = dict(status=response.status, busy_status=busy.status, data=None)
                    _body(busy, module.strict_json)
                # Explicit close is the intervention; do not send a worker signal here.
            else:
                result = dict(status=response.status, data=_body(response, module.strict_json))
        if not server.active.acquire(timeout=15):
            raise ValueError('canary did not finish client drain')
        server.active.release()
        if worker.closed or worker.lock.locked() or worker.buffer:
            raise ValueError('ambiguous worker terminal')
        result['trace'] = worker.trace
        return result

    try:
        rows = diagnostic['requests']['A']
        cases = api.exercise(rows[:api.NROWS], exchange)
        print('canary: captured protocol requests; starting fresh project turns', flush=True)
        repairs = projects.exercise(rows[api.NROWS:], exchange)
        return b''.join(json.dumps(record, separators=(',', ':'), allow_nan=False).encode() + b'\n'
                        for group in (cases, repairs) for record in group)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def receive(proc, identity, h, plan, rows, deadline, observe):
    import native_canary_inputs as inputs
    module, chat = inputs.adapter(plan['argv'][1])
    with ExitStack() as stack:
        fd = os.pidfd_open(identity['pid'])
        stack.callback(os.close, fd)
        if h.rt.identity(identity['pid']) != identity:
            raise ValueError('changed native canary owner')
        channel = _Transient(proc, fd)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_exercise, module, channel, chat, plan['diagnostic'])
            try:
                while not wait([future], timeout=.25).done:
                    observe()
                    if h.now() >= deadline:
                        raise TimeoutError('canary exercise deadline')
                payload = future.result()
            except BaseException:
                if not future.done():
                    try:
                        channel.terminate()
                    except ProcessLookupError:
                        pass
                raise
    if not 0 < len(payload) <= native_worker.MAX_OUTPUT:
        raise ValueError('invalid canary output size')
    native_worker._rows(payload, rows)
    os.set_blocking(proc.stdin.fileno(), True)
    if proc.stdin.write(b'D\n') != 2:
        raise ValueError('incomplete canary drain request')
    native_worker._receive(proc, b'D', 0, rows, deadline, observe, h.now, bare=True)
    return payload

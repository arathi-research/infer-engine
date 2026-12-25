"""Authenticated slot/GPU exporter and generation-checked native scrape relay."""
import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import secrets
import subprocess
import time

from . import picker
from .picker import read_worker
from .setup import BODY_LIMIT, SetupError, inspect_metrics, private_write, prometheus_config, secret

PORT = 19091
PANELS = [
    ('Worker slots reachable', 'picker_slots_up', 'short'),
    ('Processing slots', 'picker_busy_slots', 'short'),
    ('Total slots', 'picker_slots', 'short'),
    ('Context per slot', 'picker_context_tokens', 'short'),
    ('GPU utilization', 'picker_gpu_utilization', 'percent'),
    ('GPU memory used', 'picker_gpu_used', 'bytes'),
    ('GPU memory free', 'picker_gpu_free', 'bytes'),
    ('GPU power', 'picker_gpu_power', 'watt'),
    ('GPU temperature', 'picker_gpu_temperature', 'celsius'),
    ('Reported prompt / held tokens', 'picker_prompt_tokens', 'short'),
]


def configure(state):
    # Only convert a fresh no-target provisioning, never an active scrape config.
    config = state / 'prometheus.yml'
    if 'static_configs: []' not in config.read_text():
        raise ValueError('Expected disabled scrape config')
    credential = state / 'exporter.key'
    private_write(credential, secrets.token_hex(32) + '\n')
    path = state / 'dashboards/strata.json'
    source = json.loads(path.read_text())['panels'][0]['datasource']
    panels = []
    for i, (title, metric, unit) in enumerate(PANELS):
        stat = i < 4
        panels.append(dict(id=i+1, title=title, type='stat' if stat else 'timeseries',
                           gridPos=dict(x=i%4*6, y=0, w=6, h=4) if stat else
                           dict(x=i%2*12, y=4+(i-4)//2*8, w=12, h=8),
                           datasource=source, fieldConfig={'defaults': {'unit': unit}, 'overrides': []},
                           targets=[dict(refId='A', datasource=source, expr=metric, instant=stat, range=not stat)]))
    path.write_text(json.dumps(dict(uid='picker-health', title='Sealed worker health',
                                    schemaVersion=39, refresh='15s', time={'from':'now-30m','to':'now'}, panels=panels)))
    config.write_text(json.dumps({'scrape_configs': [slot_job(state)]}))


def slot_job(state):
    return dict(job_name='sealed-picker', scrape_interval='15s', scrape_timeout='6s',
                follow_redirects=False, authorization={'credentials_file': str(state.absolute() / 'exporter.key')},
                static_configs=[{'targets': [f'127.0.0.1:{PORT}']}])


def persistent_config(state, source):
    template = (source / 'docs/monitoring/prometheus.yml').read_text()
    native = prometheus_config(template, state.absolute(), PORT, via_exporter=True)
    return native + '  - ' + json.dumps(slot_job(state)) + '\n'


def slots(key):
    rows = json.loads(read_worker('/slots', key, 65536))
    if not isinstance(rows, list) or not rows or not all(
            isinstance(r, dict) and type(r.get('is_processing')) is bool and
            all(type(r.get(k)) is int and r[k] >= 0 for k in ('n_ctx', 'n_prompt_tokens')) for r in rows):
        raise ValueError('unknown slot schema')
    return dict(picker_slots_up=1, picker_slots=len(rows), picker_busy_slots=sum(r['is_processing'] for r in rows),
                picker_context_tokens=min(r['n_ctx'] for r in rows),
                picker_prompt_tokens=sum(r['n_prompt_tokens'] for r in rows))


def gpu():
    output = subprocess.check_output(['nvidia-smi', '-i', '0', '--format=csv,noheader,nounits',
        '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw'],
        timeout=2, text=True, stderr=subprocess.DEVNULL)
    util, used, total, temp, power = map(float, output.strip().split(','))
    if not all(map(math.isfinite, (util, used, total, temp, power))):
        raise ValueError('invalid GPU reading')
    return dict(picker_gpu_utilization=util, picker_gpu_used=used*2**20, picker_gpu_free=(total-used)*2**20,
                picker_gpu_temperature=temp, picker_gpu_power=power)


class Selection:
    """Track handoff gaps even when the new worker has the same preset."""
    def __init__(self):
        self.generation = None
        self.since = None

    def metrics(self):
        api, native = picker.router()
        try:
            with api.shared_handoff_lease():
                state = api.persisted_selection()
        except ConnectionError:
            self.generation = None
            return dict(picker_handoff=1, picker_generation_changed_seconds=0,
                        picker_expected_local=0, picker_expected_native=0)
        generation = tuple(state.get(k) for k in ('ENGINE', 'STRATA_PRESET', 'LOCAL_INVOCATION'))
        now = time.monotonic()
        if self.generation != generation:
            self.generation = generation
            self.since = now
        local = generation[0] == 'local'
        return dict(picker_handoff=0, picker_generation_changed_seconds=now - self.since,
                    picker_expected_local=int(local), picker_expected_native=int(local and generation[1] in native))


def serve(state):
    auth = 'Bearer ' + secret(state/'exporter.key', r'[0-9a-f]{64}')
    key = secret(state/'worker.key', r'[A-Za-z0-9._~+/-]+=*')
    selection = Selection()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def do_GET(self):
            if self.path not in ('/metrics', '/strata') or not hmac.compare_digest(
                    self.headers.get('Authorization', '').encode(), auth.encode()):
                self.send_error(403)
                return
            if self.path == '/strata':
                try:
                    body = read_worker('/metrics', key, BODY_LIMIT)
                    inspect_metrics(body)
                except (OSError, ValueError, http.client.HTTPException, SetupError):
                    self.send_error(503, 'Native worker unavailable')
                    return
                self.respond(body)
                return
            try:
                metrics = slots(key)
            except (OSError, ValueError, http.client.HTTPException):
                metrics = {'picker_slots_up': 0}
            try:
                metrics.update(selection.metrics())
            except OSError:
                self.send_error(503, 'Picker state unavailable')
                return
            try:
                metrics.update(gpu())
            except (OSError, ValueError, subprocess.SubprocessError):
                pass  # Missing series, not a zero GPU reading.
            self.respond(''.join(f'{name} {value}\n' for name, value in metrics.items()).encode())

        def respond(self, body):
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; version=0.0.4; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(('127.0.0.1', PORT), Handler) as server:
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['configure', 'serve', 'persistent-config'])
    parser.add_argument('state', type=Path)
    parser.add_argument('--strata-source', type=Path)
    args = parser.parse_args()
    if args.action == 'persistent-config':
        if not args.strata_source:
            parser.error('specify --strata-source')
        print(persistent_config(args.state, args.strata_source), end='')
    else:
        (configure if args.action == 'configure' else serve)(args.state)

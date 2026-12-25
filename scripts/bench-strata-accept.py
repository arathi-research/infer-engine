#!/usr/bin/env python3
"""Rehearse the candidate Strata accept hook. No public listener, engine load or vendor edits."""
import argparse
from contextlib import ExitStack
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BUNDLE = Path.home() / '.local/share/strata/terminal/0.1.45.3'
STOCK = 'd3c615f50cbfee032968a059aca039c1771abd6f8c077829f8f8fc6791b3cf97'
PATCH = HERE/'strata-0.1.45.3-accept.patch'
EMITTER = HERE/'coding_cpu_accept_emit.py'
MODEL = 'qwen3.8-flash-next-iq3_xxs'


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exchange(proc, rx):
    from coding_cpu_guard import procstat, sockets
    from coding_cpu_grant import verify_kernel_socket
    started = time.monotonic_ns()
    ticks = procstat(proc.pid)[0]
    conn = http.client.HTTPConnection('127.0.0.1', 8080, timeout=5)
    try:
        conn.connect()  # Hold the connection without even the HTTP request line.
        port = conn.sock.getsockname()[1]
        require(select.select([rx.sock], [], [], 3)[0], 'no accept receipt before HTTP')
        rx.collect(started)
        require(not rx.degraded, 'incomplete accept notification stream')
        rows = sockets(pair=(8080, port))
        servers = [r for r in rows if r.role == 'backend_accepted' and r.state == 'ESTAB']
        require(len(servers) == 1 and len(servers[0].owners) == 1, 'ambiguous accepted socket in rehearsal')
        row, = servers
        (pid, fd), = row.owners
        leg = (8080, port, fd, row.inode, row.cookie)
        require(pid == proc.pid and os.readlink(f'/proc/{pid}/fd/{fd}') == f'socket:[{row.inode}]'
                and procstat(pid)[0] == ticks and os.readlink(f'/proc/{pid}/ns/net') == os.readlink('/proc/self/ns/net'),
                'accept did not belong to the pinned backend child')
        verify_kernel_socket(8080, port, row.inode, row.cookie)
        proof = rx.take(leg)
        require(proof is not None and started <= proof.at_ns <= proof.received_ns <= time.monotonic_ns(),
                'no authenticated exact accept receipt')
        require(rx.take(leg) is None, 'accept receipt replay')
        before_http = time.monotonic_ns()
        conn.request('GET', '/health', headers={'Connection':'close'})
        with conn.getresponse() as response:
            health = json.loads(response.read(8192))
            require(response.status == 200 and health.get('model') == MODEL and health.get('loaded') is False,
                    'native health response not the unloaded IQ3 candidate')
        return dict(listener_pid=pid, start_ticks=ticks, accepted_fd=fd, accepted_inode=row.inode,
                    accepted_cookie=row.cookie, emitted_ns=proof.at_ns, received_ns=proof.received_ns,
                    http_start_ns=before_http, model=MODEL, http_status=200, loaded=False)
    finally:
        conn.close()


def probe(host_ns):
    from coding_cpu_accept import AcceptEvidence
    from coding_cpu_guard import IQ_CFG
    ns = os.readlink('/proc/self/ns/net')
    require(ns != host_ns and not list(Path('/dev').glob('nvidia*')), 'refusing to run outside private network/device mounts')
    config = json.loads(IQ_CFG.read_bytes())
    require(config['model_name'] == MODEL, 'not IQ3 configuration')
    # Neither the production key nor its log path is needed by this private server.
    config.update(api_key=secrets.token_hex(32), host='127.0.0.1', log='/tmp/iq3.log', open_browser=False)
    cfg, ready = Path('/tmp/iq3.json'), Path('/tmp/ready.json')
    cfg.write_text(json.dumps(config))
    inv = secrets.token_hex(16)  # private rehearsal, not a production systemd invocation
    with ExitStack() as stack:
        with subprocess.Popen([BUNDLE/'python/bin/python3.12','-B','-m','serve.server','--engine','strata',
                               '--config',cfg,'--lazy','--offline','--host','127.0.0.1','--port','8080',
                               '--parallel','3','--ready-file',ready,'--shutdown-timeout','3'],
                              cwd=BUNDLE, env=dict(os.environ, INVOCATION_ID=inv), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
            try:
                limit = time.monotonic()+30
                while not ready.exists():
                    require(proc.poll() is None and time.monotonic() < limit, 'private backend startup failed')
                    time.sleep(.025)
                rec = json.loads(ready.read_bytes())
                require(rec['pid'] == proc.pid and rec['model_state'] == 'unloaded' and rec['bound_port'] == 8080,
                        'wrong private readiness record')
                rx = AcceptEvidence(proc.pid, inv)
                stack.callback(rx.close)
                proof = exchange(proc, rx)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(); raise
            require(proc.returncode == 0, 'private backend shutdown failed')
    return dict(private_network=ns, host_network=host_ns, proof=proof, clean_exit=True,
                identity_scope='private child PID, start ticks, namespace, FD, inode, kernel cookie and one-use receipt')


def rehearse(output):
    os.umask(0o077)
    source = BUNDLE/'serve/server.py'
    require(sha(source) == STOCK, 'unsupported or modified stock server')
    output.mkdir(mode=0o700, exist_ok=False)
    report = dict(stock_sha256=STOCK, patch_sha256=sha(PATCH), emitter_sha256=sha(EMITTER), passed=False)
    try:
        with tempfile.TemporaryDirectory(prefix='strata-accept-', dir=output) as tmp:
            serve = Path(tmp)/'serve'
            shutil.copytree(source.parent, serve, ignore=shutil.ignore_patterns('__pycache__'))
            with PATCH.open('rb') as patch:
                subprocess.run(['patch','--batch','--fuzz=0',serve/'server.py'],stdin=patch,check=True,stdout=subprocess.DEVNULL)
            shutil.copyfile(EMITTER,serve/'coding_cpu_accept_emit.py')
            report['candidate_server_sha256'] = sha(serve/'server.py')
            ns = os.readlink('/proc/self/ns/net')
            runtime = f'/run/user/{os.getuid()}'
            child = subprocess.run(['bwrap','--die-with-parent','--unshare-net','--unshare-pid','--ro-bind','/','/',
                '--ro-bind',serve,source.parent,'--proc','/proc','--dev','/dev','--tmpfs','/tmp',
                '--perms','0700','--tmpfs',runtime,'--clearenv','--setenv','HOME',str(Path.home()),
                '--setenv','PATH','/usr/sbin:/usr/bin:/bin','--setenv','PYTHONDONTWRITEBYTECODE','1',
                '--',sys.executable,'-B',__file__,'--private-probe',ns],stdout=subprocess.PIPE,timeout=55,check=True)
            report.update(json.loads(child.stdout))
            candidate = output/'candidate'/'serve'
            candidate.mkdir(parents=True)
            for filename in ('server.py', 'coding_cpu_accept_emit.py'):
                shutil.copyfile(serve/filename, candidate/filename)
            require(sha(candidate/'server.py') == report['candidate_server_sha256'] and
                    sha(candidate/'coding_cpu_accept_emit.py') == report['emitter_sha256'], 'staged candidate changed')
            report['passed'] = True
    finally:
        report['stock_unchanged'] = sha(source) == STOCK
        (output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(output/'result.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--output-dir',type=Path)
    choice.add_argument('--private-probe',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.private_probe:
        os.umask(0o077)
        print(json.dumps(probe(args.private_probe)))
    else:
        rehearse(args.output_dir.absolute())

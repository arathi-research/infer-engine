#!/usr/bin/env python3
"""Profile the pinned 3090 QSA benchmark, never the picker. Default: preflight only."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import signal
import subprocess as sp
import sys

import deep256_host as h
import run_deep256 as runner


RUN = h.D / 'deep256-20261212T212128Z'
BENCH = RUN / 'build/qsa_rows_bench'
NCU = Path.home() / '.local/opt/nvidia-tools-13.1/opt/nvidia/nsight-compute/2025.4.1/target/linux-desktop-glibc_2_11_3-x64/ncu'
PINS = {
    BENCH: '6de6e1398afb4dcf2a38846b609914c351e3c2ec465dcb207c6ff25dfdb4e9fe',
    NCU: 'e38823ca390fb7b8521b2ddf3f10b19d880b05fe7befdcfe5ff6291381d6a137',
}
SECTIONS = ('SpeedOfLight', 'Occupancy', 'MemoryWorkloadAnalysis', 'WarpStateStats')
ATTACH_PORT = 49152
ATTACH_TARGETS = {
    'stock': (BENCH, PINS[BENCH]),
    'wave164': (RUN / 'row-opt/wave164/qsa_rows_bench',
                '8b34ea6717050077a0a2276a61be760872fd625d0cba495f9fc677ff961a1e2d'),
}
KERNELS = {
    'wide': ('block_topk_wide_kernel',),
    'split': ('topk_split_hist_kernel', 'topk_split_count_kernel', 'topk_split_emit_kernel',
              'block_scores_rows_kernel', 'attn_chunk_kernel'),
}


def preflight(attach=None):
    h.need(os.getuid() == os.geteuid() == RUN.stat().st_uid != 0, 'run as the picker owner, not sudo')
    for path, digest in ((NCU, PINS[NCU]), ATTACH_TARGETS[attach or 'stock']):
        h.need(path.resolve(strict=True) == path and h.guard.sha(path) == digest, 'changed tool: '+path.name)
    sections = h.guard.cmd(str(NCU), '--config-file', 'off', '--list-sections', timeout=20)
    h.need(all(s in sections for s in SECTIONS), 'missing Nsight sections')
    cfg = h.guard.load(RUN/'winner.json')
    h.need(h.control() == cfg, 'deployed recipe changed')
    return cfg


def command(work, label, lib_dir, *, attach=None):
    # Only the system manager runs privileged. The profiler and its one child
    # run as the operator with a transient performance-monitoring capability.
    properties = ('CapabilityBoundingSet=CAP_PERFMON', 'AmbientCapabilities=CAP_PERFMON',
                  'NoNewPrivileges=yes', 'ProtectSystem=strict', 'ReadWritePaths='+str(work),
                  'PrivateTmp=yes', 'ProtectKernelTunables=yes', 'RestrictNamespaces=yes',
                  'KillMode=control-group', 'ExitType=cgroup', 'TimeoutStopSec=10',
                  'MemoryMax=8G', 'MemorySwapMax=0', 'LimitCORE=0', 'UMask=0077')
    env = ('HOME='+str(work), 'TMPDIR='+str(work), 'LD_LIBRARY_PATH='+lib_dir,
           'CUDA_VISIBLE_DEVICES=0', 'STRATA_QSA_ROWS=1', 'STRATA_TOPK_SPLIT='+str(int(label == 'split')))
    if attach:
        # SSH's server-side connection must reach the target. Do not expose the
        # profiling protocol to the LAN, even if ncu binds a wildcard address.
        properties += ('RuntimeMaxSec=600', 'IPAddressDeny=any', 'IPAddressAllow=localhost',
                       'RestrictNetworkInterfaces=lo')
        env += ('NV_COMPUTE_PROFILER_LOCAL_CONNECTION_OVERRIDE=tcp',)
        options = ['--mode', 'launch', '--port', str(ATTACH_PORT), '--max-connections', '1']
    else:
        properties += ('PrivateNetwork=yes', 'RuntimeMaxSec=180')
        options = ['--target-processes', 'application-only', '--clock-control', 'none',
                   '--graph-profiling', 'node', '--kernel-name-base', 'function',
                   '--kernel-name', 'regex:^('+'|'.join(KERNELS[label])+')$',
                   '--filter-mode', 'per-launch-config', '--launch-skip', '6', '--launch-count', '1',
                   *(arg for s in SECTIONS for arg in ('--section', s)), '--export', str(work/label)]
    return ['/usr/bin/sudo', '-n', '/usr/bin/systemd-run', '--quiet', '--collect', '--wait', '--pipe',
            '--no-ask-password', '--expand-environment=no', '--service-type=exec',
            '--uid='+str(os.getuid()), '--gid='+str(os.getgid()), '--working-directory='+str(work),
            *('--property='+s for s in properties), *('--setenv='+s for s in env),
            str(NCU), '--config-file', 'off', *options,
            str(ATTACH_TARGETS[attach or 'stock'][0]), '--ctx', '250000', '--max-context', '262144',
            '--iters', '10', '--no-dense']


def verify_report(summary, label):
    metrics = ('sm__warps_active.avg.pct_of_peak_sustained_active', 'dram__bytes.sum.per_second',
               'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio')
    pending = set(KERNELS[label])
    for row in csv.DictReader(io.StringIO(summary)):
        kernel = row.get('Kernel Name')
        if not kernel:  # units row
            continue
        try:
            values = [float(row[key].replace(',', '')) for key in metrics]
        except (KeyError, ValueError, AttributeError) as exc:
            raise h.Blocked('unavailable counters: '+kernel) from exc
        h.need(values[0] > 0 and all(math.isfinite(x) and x >= 0 for x in values),
               'invalid counter data: '+kernel)
        pending.difference_update(name for name in KERNELS[label] if name in kernel)
    h.need(not pending, 'missing kernels: '+', '.join(sorted(pending)))


def capture(work, label, lib_dir):
    h.unowned(h.rt)
    h.clients()
    h.need(not h.cancelled.is_set(), 'cancelled')
    report = work/(label+'.ncu-rep')
    log = work/(label+'.log')
    # The transient unit owns the deadline. Wait for group cleanup before returning the GPU.
    with log.open('x') as out:
        result = sp.run(command(work, label, lib_dir), stdin=sp.DEVNULL, stdout=out, stderr=sp.STDOUT)
    h.unowned(h.rt)
    h.clients()
    h.need(result.returncode == 0 and report.is_file() and report.stat().st_size,
           f'{label} capture failed; see {log}')
    summary = h.guard.cmd(str(NCU), '--config-file', 'off', '--import', str(report),
                          '--page', 'raw', '--csv', timeout=60)
    with (work/(label+'.csv')).open('x') as out:
        out.write(summary)
    verify_report(summary, label)
    print('Verified:', report, flush=True)


def _check_port():
    h.need(not h.guard.sockets(listener=ATTACH_PORT), f'Nsight port {ATTACH_PORT} is busy')


def _interactive(work, lib_dir, target):
    h.unowned(h.rt)
    h.clients()
    _check_port()
    h.need(not h.cancelled.is_set(), 'cancelled')
    # ncu prints "Waiting" before the target reaches cuInit. A premature scan
    # reports no attachable processes. Observe the listener without connecting.
    with sp.Popen(command(work, 'wide', lib_dir, attach=target), stdin=sp.DEVNULL) as proc:
        deadline = h.now() + 15
        while h.now() < deadline:
            if h.guard.sockets(listener=ATTACH_PORT):
                print(f'{target} ready on {ATTACH_PORT}. Refresh Interactive Profile > Attach over SSH. '
                      'Select qsa_rows_bench, Clock Control: None. Session limit: 10 minutes.', flush=True)
                break
            try:
                proc.wait(timeout=.2)
                break
            except sp.TimeoutExpired:
                continue
        else:
            print('No target listener detected yet; inspect Nsight output. Session limit: 10 minutes.', flush=True)
        status = proc.wait()
    h.save(work/'attach.json', dict(port=ATTACH_PORT, exit=status, benchmark=ATTACH_TARGETS[target][1]))
    h.unowned(h.rt)
    h.clients()
    h.need(status == 0, 'interactive session stopped or timed out')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='authenticate in your terminal, reserve GPU and capture both reports')
    mode.add_argument('--attach', nargs='?', const='stock', choices=ATTACH_TARGETS,
                      help='wait for Windows Nsight Compute Interactive Profile over SSH')
    args = parser.parse_args()
    os.umask(0o077)
    cfg = preflight(args.attach)
    print('Pinned benchmark and Nsight sections verified. No persistent permission changes.', flush=True)
    if not (args.run or args.attach):
        return
    h.need(sys.stdin.isatty(), 'use an interactive SSH terminal (ssh -t)')
    if args.attach:
        _check_port()
    # Never ask for credentials while the picker is down. sudo owns the prompt.
    sp.run(['/usr/bin/sudo', '-v'], check=True, timeout=90)
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: h.cancelled.set())
        work = runner.fresh(RUN, 'ncu')
        print('Reports:', work, flush=True)
        with h.window(RUN, work):
            if args.attach:
                _interactive(work, cfg['lib_dirs'][0], args.attach)
            else:
                for label in KERNELS:
                    capture(work, label, cfg['lib_dirs'][0])
    finally:
        sp.run(['/usr/bin/sudo', '-k'], check=True)
    with h.guard.locks():
        row, owner = h.admit()
        h.need(owner == h.guard.load(work/'restored.json'), 'return generation drift')
        h.attest(row, cfg, h.guard.load(RUN/'manifest.json')['files'][cfg['exe']]['sha256'])
    h.record(RUN, 'ncu-attach-ended' if args.attach else 'ncu-complete', receipt=work.name)
    if args.run:
        print(f"Copy from PowerShell: scp '<user>@<host>:{work}/*.ncu-rep' .")


if __name__ == '__main__':
    main()

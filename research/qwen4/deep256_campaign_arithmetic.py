"""Matched native expert arithmetic. Only the campaign driver may grant CUDA access."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_coding_routes as routes
from deep256_panel import Invalid, need

ARM = 'arithmetic'
WIDTHS = (1, 2, 4, 6)
STAGES = {'act': 2048, 'hidden': 512, 'down': 2048}
CELLS = 8 * len(WIDTHS)
LIMIT = 64 << 10
SOURCE = Path(__file__).with_name('deep256_expert_arithmetic.cpp').resolve()
NATIVE_GGUF = '2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7'


def _offsets(layout, selected):
    rows = layout.splitlines()[1:]
    need(len(rows) == 40 and len(selected) == 8, 'incomplete expert selection')
    offsets = []
    for band, (layer, expert) in enumerate(selected):
        need(layer // 5 == band and 0 <= expert < 256, 'invalid expert selection')
        index, gu, down_type, _, stride, gate, up, proj = map(int, rows[layer].split())
        need((index, gu, down_type, stride) == (layer, 23, 12, down.BLOB_BYTES), 'wrong expert layout')
        offsets.extend([gate + expert * down.GU_BYTES, up + expert * down.GU_BYTES,
                        proj + expert * down.DOWN_BYTES])
    return offsets


def selection(capture, gguf):
    # The build separately checks all 120 absolute tensor ranges against the GGUF header.
    raw = (gguf.parent/'pack-trunk40/native_experts.txt').read_bytes()
    need(hashlib.sha256(raw).hexdigest() == down.PINS['native_layout'], 'different native layout')
    with routes.source(capture) as (stream, _, _):
        offsets = _offsets(raw.decode('ascii'), routes.first_extras(stream))
    return dict(capture=str(capture), dump_sha256=routes.NATIVE, native=str(gguf), offsets=offsets)


def _metric(row, length):
    fields = {'n', 'mismatch', 'bit_mismatch', 'cpu_repeat', 'gpu_repeat', 'l1_num', 'l1_den', 'max_abs'}
    need(type(row) is dict and row.keys() == fields, 'wrong metric schema')
    for name in ('n', 'mismatch', 'bit_mismatch', 'cpu_repeat', 'gpu_repeat'):
        need(type(row[name]) is int and 0 <= row[name] <= length, 'wrong component count')
    n, mismatch = row['n'], row['mismatch']
    need(n == length and mismatch <= row['bit_mismatch'] and row['cpu_repeat'] == row['gpu_repeat'] == 0,
         'unmatched shape or unstable repeat')
    error, norm, peak = row['l1_num'], row['l1_den'], row['max_abs']
    need(all(type(v) in (float, int) and 0 <= v < 1e45 for v in (error, norm, peak)) and norm > 0 and
         peak <= error <= peak * mismatch * (1 + 1e-10) and (peak > 0) == bool(mismatch), 'invalid error norms')


def _aggregate(metrics):
    numerator = math.fsum(m['l1_num'] for m in metrics)
    denominator = math.fsum(m['l1_den'] for m in metrics)
    ratio = numerator / denominator
    need(math.isfinite(ratio), 'nonfinite aggregate')
    return dict(components=sum(m['n'] for m in metrics), numeric_differences=sum(m['mismatch'] for m in metrics),
                bit_differences=sum(m['bit_mismatch'] for m in metrics),
                differing_cells=sum(m['bit_mismatch'] > 0 for m in metrics), relative_l1=ratio,
                max_abs=max(m['max_abs'] for m in metrics))


def reduce(raw):
    need(type(raw) is bytes and 0 < len(raw) <= LIMIT and raw.endswith(b'\n') and raw.count(b'\n') == CELLS,
         'incomplete arithmetic evidence')
    rows = []
    for i, line in enumerate(raw[:-1].split(b'\n')):
        try:
            row = down._json(line)
        except (ValueError, RecursionError):
            raise Invalid('malformed arithmetic evidence') from None
        width = WIDTHS[i % len(WIDTHS)]
        need(type(row) is dict and row.keys() == {'expert', 'width', *STAGES} and
             type(row['expert']) is type(row['width']) is int and (row['expert'], row['width']) == (i // 4, width),
             'unexpected arithmetic cell')
        for name, channels in STAGES.items():
            _metric(row[name], width * channels)
        if i >= len(WIDTHS):
            need(row['act'] == rows[i % len(WIDTHS)]['act'], 'input quantization depends on expert')
        rows.append(row)
    stages = {name: _aggregate([r[name] for r in rows]) for name in STAGES}
    by_width = {str(width): _aggregate([r['down'] for r in rows if r['width'] == width]) for width in WIDTHS}
    return dict(passed=False, serving=False, timed=False, repeat_mismatches=0,
                bitwise_equal=not stages['down']['bit_differences'], active_rows=8 * sum(WIDTHS), cells=CELLS,
                stages=stages, down_by_width=by_width, payload_sha256=hashlib.sha256(raw).hexdigest())


def native_inputs(run):
    stage = run/guard.ARITHMETIC
    manifest = down._json((stage/'build.json').read_bytes())
    root = run.parent.parent/'strata/build/sm86'
    return [SOURCE, root/'libstrata_kernels_cpu.a', root/'libstrata_quant.a', root/'libstrata_kernels.a',
            Path(manifest['selection']['capture'])/'comparison/capture/routes.dump']


def prepare(stock, run, track):
    from deep256_campaign_device import UNIT_S
    stage = run/guard.ARITHMETIC
    guard.owned(stage, mode=0o700, directory=True)
    path = stage/'build.json'
    guard.owned(path, mode=0o400)
    manifest = down._json(path.read_bytes())
    need(track == manifest['track'] == guard.ARITHMETIC and manifest['protocol'] == 1 and
         manifest['engine_sha256'] == down.PINS['helpfix'] and manifest['cpu_control'] == 'cpu-control: 32 repeat pairs'
         and manifest['unit_properties'] == down.UNIT_PROPERTIES and manifest['host_floors'] == down.HOST_FLOORS and
         manifest['model_layout']['proven_tensor_ranges'] == 120, 'unexpected arithmetic build')
    binary = stage/(track+'-probe')
    guard.owned(binary, mode=0o500)
    args = stock['args']
    gguf = Path(args[args.index('--native')+1])
    capture = Path(manifest['selection']['capture'])
    need(capture.parent == run.parent and manifest['selection'] == selection(capture, gguf) and
         str(SOURCE) in manifest['inputs'] and str(gguf) in manifest['inputs'] and
         list(manifest['outputs']) == [str(binary)], 'unbound native selection or program')
    down.verify_build(manifest)
    runtime = Path(manifest['installed_cuda_compile'][0]).parent.parent/'lib64'
    argv = [str(binary), str(gguf), *map(str, manifest['selection']['offsets'])]
    probe = dict(down.device_spec(stage, runtime, argv, LIMIT), text_rows=CELLS)
    return dict(profile='SOLO', order=[ARM], minimum_s=UNIT_S+55, arm_s=UNIT_S, primary='bitwise_equal',
                serving=False, retries=0, probes={ARM: probe}, properties=down.UNIT_PROPERTIES,
                build_sha256=down._digest(path), dispatches=CELLS, rows=8*sum(WIDTHS), seed=173)


def execute(window, fixtures, validate):
    from deep256_campaign_device import _probe

    def compare(win):
        raw = _probe(win, ARM, validate)
        with (win.work/'arithmetic.jsonl').open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o400)
        return reduce(raw)

    return window.execute(compare)


def replay(run, journal):
    """Recompute native differences only after authenticating the release and device identity."""
    import deep256_host  # establish the sealed host module search path before loading the paging reader
    import deep256_campaign_handoff as handoff

    guard.private(run, run.parent, 42)
    evidence = handoff._Evidence(run)
    plan = evidence.sealed('plan.json')
    track = guard.ARITHMETIC
    directory = Path(plan['campaign'])
    guard.private(directory, run.parent)
    ledger = handoff._Evidence(directory)
    start, finish = ledger.rows(track+'.jsonl')
    prior, parent = ledger.rows(guard.FRONTIER+'.jsonl')
    boot = start['boot']
    spec = plan['spec']
    need(ledger.files[track+'.jsonl'] == journal and start == ledger.sealed(track+'.json') and
         start['event'] == 'reserve' and finish['event'] == 'finish' and
         prior['track'] == parent['track'] == guard.FRONTIER and parent['prev'] == guard.digest(prior) and
         parent['restored'] is True and parent['at'] <= start['at'] and start['prev'] == guard.digest(parent) and
         spec['parent'] == ledger.files[guard.FRONTIER+'.jsonl'] and boot == parent['boot'] == finish['boot'] and
         finish['prev'] == guard.digest(start) and finish['restored'] and finish['outcome'] == 'completed' and
         start['track'] == finish['track'] == plan['track'] == track and start['issue'] == finish['issue'] == plan['issue'] == 42
         and plan['run'] == str(run) and guard.digest(plan) == start['plan'] and
         start['seconds'] == plan['seconds'] == guard.limit(track) and
         0 < finish['elapsed'] == finish['at']-start['at'] <= plan['seconds'], 'wrong arithmetic journal')
    build = run/track/'build.json'
    binary = run/track/(track+'-probe')
    command = spec['probes'][ARM]['probe_argv']
    manifest = evidence.sealed(str(build.relative_to(run)))
    need(plan['binary'] == down.PINS['helpfix'] and spec['order'] == [ARM] and spec['properties'] == down.UNIT_PROPERTIES
         and spec['build_sha256'] == evidence.files[str(build.relative_to(run))] == plan['inputs'][str(build)]['sha']
         and command[0] == str(binary) and command[1] == manifest['selection']['native'] and
         command[2:] == list(map(str, manifest['selection']['offsets'])) and
         plan['inputs'][command[1]]['sha'] == NATIVE_GGUF and manifest['selection']['dump_sha256'] == routes.NATIVE and
         plan['inputs'][str(binary)]['sha'] == manifest['outputs'][str(binary)]['sha256'] == down._digest(binary),
         'wrong arithmetic inputs')
    before, after = handoff._restored(evidence, boot)
    host = handoff._Host(evidence.sealed('comparison/paging.json'), boot, finish['elapsed'], clean=True)
    handoff._stock_release(evidence, before, host)
    owner = handoff._probe(evidence, spec, ARM, boot, host)
    exit_state = evidence.sealed('comparison/arithmetic/exit.json')
    raw = evidence.read('comparison/arithmetic.jsonl')
    receipt = evidence.sealed('comparison/arithmetic/receipt.json')
    need(before == plan['predecessor'] and owner['invocation'] not in (before['invocation'], after['invocation']) and
         exit_state == dict(rc=0, clean=True, parity_rejected=False) and receipt['bytes'] == len(raw),
         'unbound native release')
    result = reduce(raw)
    decision = evidence.sealed('decision.json')
    need(decision['plan'] == start['plan'] and decision['deployment'] is False and
         guard.digest(decision['result']) == guard.digest(result) and
         finish['elapsed'] <= decision['charged_s'] <= guard.TOTAL and
         decision['remaining_s'] == guard.TOTAL - decision['charged_s'], 'different arithmetic result')
    return dict(result, evidence_sha256=guard.digest(dict(files=evidence.files, ledger=ledger.files)),
                journal_sha256=journal, plan_sha256=start['plan'], deployment=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    build = modes.add_parser('build')
    build.add_argument('run', type=Path)
    build.add_argument('capture', type=Path)
    archive = modes.add_parser('replay')
    archive.add_argument('run', type=Path)
    archive.add_argument('--journal-sha256', required=True)
    archive.add_argument('--evidence-sha256', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == 'build':
        root = Path(os.environ['INFER_DATA_DIR'])
        guard.private(args.run, root/'qwen4-trial/optimization', 42)
        guard.private(args.capture, args.run.parent, 37)
        gguf = root/'models/Qwen4-35B-A3B-UD-IQ4_XS/strata-q4_lite/trunk40.gguf'
        manifest = down.build(args.run, arithmetic=selection(args.capture, gguf))
        print(manifest['cpu_control'])
        return 0
    try:
        result = replay(args.run.absolute(), args.journal_sha256)
        need(result['evidence_sha256'] == args.evidence_sha256, 'changed arithmetic evidence')
        print(json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False))
    except (Invalid, OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, OverflowError):
        print('Arithmetic replay rejected: invalid or unavailable evidence.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

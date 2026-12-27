"""One stock-bracketed, no-listener SM86 probe per approved track. No serving changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_dense_build as dense
import deep256_dense_score as dense_score
import deep256_fused_build as fused
import deep256_matrix_score as score
import deep256_matrix_shapes as shapes
from deep256_panel import Invalid, need
import deep256_sm86 as sm86

HERE = Path(__file__).resolve().parent
ISSUES = {guard.FUSED: 52, guard.DENSE: 53}
ARM = 'matrix'


def marker(track):
    return HERE/('deep256_'+track.replace('-', '_')+'.sha256')


def _build(run, track):
    need(track in ISSUES, 'unregistered device track')
    stage = run/track
    guard.owned(stage, mode=0o700, directory=True)
    binary = stage/(track+'-probe')
    guard.owned(binary, mode=0o500)
    path = stage/'build.json'
    guard.owned(path, mode=0o400)
    raw = path.read_bytes()
    m = down._json(raw)
    pin = marker(track).read_text().strip()
    need(m['protocol'] == 1 and m['engine_sha256'] == down.PINS['helpfix'] and m['track'] == track and
         re.fullmatch('[a-f0-9]{64}', pin) and m['outputs'][str(binary)]['sha256'] == pin and
         '--generate-code=arch=compute_86,code=[compute_86,sm_86]' in m['installed_cuda_compile'],
         'unapproved SM86 probe')
    need(str(Path(sm86.__file__).resolve()) in m['inputs'], 'missing SM86 inspector')
    if track == guard.FUSED:
        need(m['outputs'][str(stage/'gpu.mix')]['sha256'] == score.GPU_MIX and
             all(str(p) in m['inputs'] for p in (fused.FIXTURE, fused.OVERLAY)), 'missing native mode-8 inputs')
        sm86.fused_sites(m['image']['kernels'])
    else:
        need(str(dense.FIXTURE) in m['inputs'], 'missing signed tensor fragment')
        dense.verify(m['image']['kernels'])
    return m, hashlib.sha256(raw).hexdigest(), pin


def native_inputs(run):
    track, = (name for name in ISSUES if (run/name).is_dir())
    manifest, _, _ = _build(run, track)
    return [marker(track), *map(Path, manifest['inputs'])]


def recipe(run, track, manifest, sha, pin):
    from deep256_campaign_device import UNIT_S
    stage = run/track
    runtime = Path(manifest['installed_cuda_compile'][0]).parent.parent/'lib64'
    args = [str(stage/(track+'-probe')), '--both']
    if track == guard.FUSED:
        args.append(str(stage/'gpu.mix'))
    probe = dict(down.device_spec(stage, runtime, args, score.LIMIT), text_rows=1)
    if track == guard.FUSED:
        probe['env']['STRATA_EXP_MODE'] = '8'
        probe['argv'].insert(-len(args), 'STRATA_EXP_MODE=8')
    primary = {guard.FUSED: 'resident_mix', guard.DENSE: 'dense_by_width'}[track]
    return dict(profile='SOLO', order=[ARM], minimum_s=UNIT_S+55, arm_s=UNIT_S, primary=primary,
                serving=False, retries=0, probes={ARM: probe}, properties=down.UNIT_PROPERTIES, seed=173,
                build_sha256=sha, probe_sha256=pin, warmups=32, launches=128, triplets=12)


def prepare(stock, run, track):
    m, sha, pin = _build(run, track)
    guard.private(run, run.parent, ISSUES[track])
    need(m['inputs'][stock['exe']]['sha256'] == down.PINS['helpfix'], 'incomplete build provenance')
    down.verify_build(m)
    return recipe(run, track, m, sha, pin)


def verify(plan):
    track, run, frozen = plan['track'], Path(plan['run']), plan['inputs']
    m, sha, pin = _build(run, track)
    spec = plan['spec']
    need(plan['issue'] == ISSUES[track] and plan['cfg'] == plan['trial'] and plan['profile'] == 'SOLO' and
         plan['binary'] == down.PINS['helpfix'] == frozen[plan['cfg']['exe']]['sha'] and
         sha == frozen[str(run/track/'build.json')]['sha'] and
         spec == dict(recipe(run, track, m, sha, pin), parent=spec['parent']) and
         all(frozen[p]['sha'] == info['sha256'] for key in ('inputs', 'outputs') for p, info in m[key].items()) and
         all(down._digest(Path(p)) == info['sha256'] for p, info in m['outputs'].items()), 'unbound GPU plan')
    return m


def reduce(raw, track, m):
    need(track in ISSUES, 'unknown matrix workload')
    try:
        evaluate = score.fused if track == guard.FUSED else dense_score.reduce
        return evaluate(raw, m['image']['kernels'])
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as e:
        raise Invalid('malformed device evidence') from e


def execute(window, fixtures, validate):
    from deep256_campaign_device import _probe

    def compare(win):
        raw = _probe(win, ARM, validate)
        shapes.write(win.work/'matrix.json', raw)
        return reduce(raw, win.plan['track'], verify(win.plan))

    return window.execute(compare)


def _chronology(plan, ledger, journal):
    """Bind all preceding handbacks. The terminal record is not a timing grant."""
    track = plan['track']
    directory = Path(plan['campaign'])
    def history_rows(name):
        rows = ledger.rows(name+'.jsonl')
        if name != track:
            need(plan['inputs'][str(directory/(name+'.jsonl'))]['sha'] == ledger.files[name+'.jsonl'],
                 'historical journal changed')
        return rows
    first, reserved, stopped = history_rows('ledger')
    review, *other = history_rows('remainder')
    need(first == guard.initial(first['boot'], first['at']) and stopped['outcome'] == 'unsafe' and
         reserved['prev'] == guard.digest(first) and stopped['prev'] == guard.digest(reserved) and
         stopped['restored'] and review['sha256'] == ledger.files['ledger.jsonl'] == plan['after_paging'] and
         review == ledger.sealed('paging-review.json') and review['prev'] == guard.digest(stopped) and
         ledger.files['remainder.jsonl'] == 'dc29f8a2bde55e01bda053445b9c7f0772d087003e8a7af6937ff70226d42194',
         'wrong reviewed ledger')
    # Preserve the campaign's sequential binary64 additions down to the last bit.
    previous, cost = review, stopped['elapsed']
    for start, end in zip(other[::2], other[1::2], strict=True):
        need(start['prev'] == guard.digest(previous) and end['prev'] == guard.digest(start) and
             end['restored'] and end['outcome'] != 'unsafe', 'invalid reviewed return')
        previous, cost = end, cost+end['elapsed']
    history = []
    for name in (guard.STUDY, *guard.CHAIN_CAPS):
        if name != track and name in guard.MATRIX_CAPS and str(directory/(name+'.jsonl')) not in plan['inputs']:
            need(not any(os.path.lexists(directory/(name+ext)) for ext in ('.json', '.jsonl')), 'omitted journal')
            continue
        start, end = history_rows(name)
        need(start == ledger.sealed(name+'.json') and start['prev'] == guard.digest(previous) and
             start['boot'] == end['boot'] == first['boot'] and start['track'] == end['track'] == name and
             start['issue'] == end['issue'] and start['event'] == 'reserve' and end['event'] == 'finish' and
             previous['at'] <= start['at'] <= first['at']+guard.LIFETIME-start['seconds'] and
             cost+start['seconds'] <= guard.TOTAL and start['seconds'] == guard.limit(name) and
             end['prev'] == guard.digest(start) and
             (name == track or end['restored'] is True and end['outcome'] in ('completed', 'rejected')) and
             0 < end['elapsed'] == end['at']-start['at'] <= start['seconds'], 'wrong matrix chain')
        cost += end['elapsed']
        if name == track:
            break
        need(plan['inputs'][str(directory/(name+'.json'))]['sha'] == ledger.files[name+'.json'],
             'reservation witness changed')
        if name == guard.ARITHMETIC:
            need(ledger.files[name+'.jsonl'] == 'd0c28bfe7f0efab69f743196fe50d0f97ca3035b4ac988788376a806df1ab827'
                 and end['outcome'] == 'completed', 'unrecognized arithmetic handback')
        previous = end
        history.append(name)
    need(name == track and start['issue'] == ISSUES[track] and
         ledger.files[track+'.jsonl'] == journal and start['plan'] == guard.digest(plan) and
         plan['spec']['parent'] == ledger.files[history[-1]+'.jsonl'] and
         plan['seconds'] == start['seconds'] and plan['recovery'] == guard.RESERVE, 'unbound matrix receipt')
    return history, end, cost


def _chain(plan, ledger, journal):
    history, finish, cost = _chronology(plan, ledger, journal)
    need(finish['restored'] is True and finish['outcome'] == 'completed', 'incomplete matrix handback')
    return history, finish, cost


def _receipt(run, journal, *, stopped):
    import deep256_host  # establish the sealed host module path
    import deep256_campaign_handoff as handoff

    evidence = handoff._Evidence(run)
    p = evidence.sealed('plan.json')
    track = p['track']
    guard.private(run, deep256_host.D, ISSUES[track])
    directory = Path(p['campaign'])
    guard.private(directory, run.parent)
    ledger = handoff._Evidence(directory)
    if stopped:
        history, finish, cost = _chronology(p, ledger, journal)
        need(track == guard.DENSE and finish['outcome'] == 'unsafe' and finish['restored'] is False
             and not os.path.lexists(run/'comparison/verified.json') and not os.path.lexists(run/'decision.json'),
             'not a stopped dense handback')
        before, after = handoff._restart(evidence, finish['boot'])
    else:
        history, finish, cost = _chain(p, ledger, journal)
        before, after = handoff._restored(evidence, finish['boot'])
    need(p['run'] == str(run) and p['predecessor'] == handoff.predecessor(directory, history=history),
         'changed stock continuity')
    manifest = verify(p)
    boot = finish['boot']
    host = handoff._Host(evidence.sealed('comparison/paging.json'), boot, finish['elapsed'], clean=True)
    handoff._stock_release(evidence, before, host)
    owner = handoff._probe(evidence, p['spec'], ARM, boot, host)
    exit_state = evidence.sealed('comparison/matrix/exit.json')
    raw = evidence.read('comparison/matrix.json')
    receipt = evidence.sealed('comparison/matrix/receipt.json')
    need(before == p['predecessor'] and owner['invocation'] not in (before['invocation'], after['invocation']) and
         exit_state == dict(rc=0, clean=True, parity_rejected=False) and receipt['bytes'] == len(raw),
         'unbound CUDA release')
    if stopped:
        result, _ = dense_score.diagnostics(raw, manifest['image']['kernels'])
        result.update(outcome='blocked', timing_admissible=False, handback_verified=False)
    else:
        result = reduce(raw, track, manifest)
        decision = evidence.sealed('decision.json')
        need(decision['plan'] == guard.digest(p) and decision['deployment'] is False and
             guard.digest(decision['result']) == guard.digest(result) and decision['charged_s'] == cost and
             decision['remaining_s'] == guard.TOTAL-cost, 'different matrix decision')
    return dict(result, evidence_sha256=guard.digest(dict(files=evidence.files, ledger=ledger.files)),
                journal_sha256=journal, plan_sha256=guard.digest(p), charged_s=cost, elapsed_s=finish['elapsed'])


def replay(run, journal):
    return _receipt(run, journal, stopped=False)


def audit_stop(run, journal):
    """Read-only numerical diagnostics. No timings, decision, release or continuation."""
    return _receipt(run, journal, stopped=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    build = sub.add_parser('build')
    build.add_argument('run', type=Path)
    build.add_argument('census', type=Path)
    sub.add_parser('build-dense').add_argument('run', type=Path)
    for name in ('replay', 'audit-stop'):
        archive = sub.add_parser(name)
        archive.add_argument('run', type=Path)
        archive.add_argument('--journal-sha256', required=True)
        archive.add_argument('--evidence-sha256', required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if args.mode in ('build', 'build-dense'):
        m = fused.build(args.run, args.census) if args.mode == 'build' else dense.build(args.run)
        binary = args.run/m['track']/(m['track']+'-probe')
        print(json.dumps(dict(m['image'], binary_sha256=m['outputs'][str(binary)]['sha256'])))
    else:
        reader = replay if args.mode == 'replay' else audit_stop
        result = reader(args.run, args.journal_sha256)
        need(result['evidence_sha256'] == args.evidence_sha256, 'unexpected GPU evidence fingerprint')
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

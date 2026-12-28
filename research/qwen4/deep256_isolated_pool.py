"""Replay the paced CPU pool comparison with serving traffic isolated."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import need
import deep256_paced_study as paced
import deep256_pool_study as pool
import deep256_single_study as single

ISSUE = 83
TRACK = 'pool-isolated'
PLAN_SHA256 = '2777c32e35eb0a2528bffa10994f8fea97dc2f2e1d9f55677a178d7a0bc780f8'
MATRICES_SHA256 = 'f665ab15b06286cfeac01e471fce88fc4da94560596a3732d8af923c7b5d868b'
PROBE_SHA256 = 'd3b7cac3143746647de25e246b4a75366daf45e21507c833d34cb9a68039d9f1'


def comparison(stage, manifest):
    """Authenticate the actual frozen inputs and outputs of the #79 comparison."""
    outputs = manifest['outputs']
    plan, probe = stage/pool.PLAN, stage/single.EXE
    need(manifest['track'] == TRACK and manifest['matrices_sha256'] == MATRICES_SHA256 and
         outputs[str(plan)]['sha256'] == PLAN_SHA256 and
         outputs[str(probe)]['sha256'] == PROBE_SHA256, 'different paced comparison')


def _inputs(stage, pack, manifest):
    comparison(stage, manifest)
    return pool._inputs(stage, pack, manifest)


def build(run, capture):
    result = pool.build(run, capture, issue=ISSUE, track=TRACK, paced_source=Path(__file__).resolve())
    stage = run/TRACK
    comparison(stage, down._json((stage/'build.json').read_bytes()))
    return result


def measure(run, digest):
    return single._measure(run, digest, issue=ISSUE, track=TRACK, inputs=_inputs,
                           check=partial(pool.validate, paced=True), decide=paced.score,
                           order=pool.ORDER, timeout=180, invoke=paced.invoke,
                           evidence=paced.thermal_evidence, temperature=paced.temperature, isolated=True)


def replay(run, digest):
    result = single._replay(run, digest, issue=ISSUE, track=TRACK, decide=paced.score, isolated=True)
    stage = run/TRACK
    manifest = down._json((stage/'build.json').read_bytes())
    _inputs(stage, Path(manifest['pack']), manifest)
    path = stage/paced.TELEMETRY
    guard.owned(path, mode=0o400)
    need(down._digest(path) == result['temperature_sha256'], 'changed thermal evidence')
    paced.validate_thermal(path)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'measure', 'replay'))
    parser.add_argument('run', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'build':
        need(args.capture and not args.sha256, 'build requires --capture only')
        result = build(args.run, args.capture)
    else:
        need(args.sha256 and not args.capture, 'expected --sha256 only')
        result = (measure if args.action == 'measure' else replay)(args.run, args.sha256)
    print(json.dumps(result, sort_keys=True, allow_nan=False))

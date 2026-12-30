"""Read the sealed #223 A1 prefix. This is not a completed comparison or a grant."""
import argparse
import json
import os
from pathlib import Path

import deep256_campaign_guard as guard
from deep256_campaign_guard import require
import native_parity_result as parity
import native_release_plan as ticket
import native_release_result as result

PLAN = 'c5637646469f15fe787b29f49ad942a0cf7f1fbacd8e2a7fe3fc51a50c2243a5'
ATTEMPT = '81b635fdf50828d164a3c943bd5219650f0ee65e2955c7827bfea76f011f0119'
CAPTURE = '7648327f42798ba1317017bd2283cf90f647a3286eb62364c94e27e5108833b6'


def review(run):
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(run, root, ticket.ISSUE)
    files = parity.handoff._Evidence(run)
    plan, attempt = files.sealed('plan.json'), files.sealed('attempt.json')
    require(guard.digest(plan) == attempt['plan'] == PLAN and plan['run'] == str(run) and
            guard.digest(attempt) == ATTEMPT, 'not the rejected probe attempt')
    require(not any(os.path.lexists(run/name) for name in ('diagnostic.json', 'handback.json',
            'comparison/panel.json', 'comparison/B1', 'comparison/B2', 'comparison/A2')),
            'not an isolated A1 prefix')
    saved = files.sealed('comparison/A1/capture.json')
    require(guard.digest(saved) == CAPTURE, 'unrecognized first control')
    record, bundle = result.arm_proof(run, plan, 'A1', [], saved['seals'])
    require(guard.digest(record) == CAPTURE, 'changed first control')
    observed = result.observe(plan, [record], {'A1': bundle}, ticket.reference(plan))
    require(observed['difference'] is None and not observed['cases'], 'first control did not reproduce')
    proof = parity._return_evidence(files, plan, [record], attempt, ticket)
    host = proof['host']
    require(proof['ledger'] == 'rejected' and proof['restored'] is True and host['clean'] is True and
            host['observer_warning'] is False and host['terminal_swap_in'] == 0, 'unverified rejected window')
    review = dict(plan_sha256=PLAN, record_sha256=CAPTURE, return_sha256=guard.digest(proof),
                  metrics_sha256=guard.digest(observed['metrics']), host=host, restored=True,
                  interruption='rejected', arms=1, matched_pairs=3, timing=False, deployment=False)
    return review, plan, record, bundle


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    review_result, *_ = review(cli.parse_args().run)
    print(json.dumps(dict(review_result, prefix_sha256=guard.digest(review_result)), sort_keys=True))

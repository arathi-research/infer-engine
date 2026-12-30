#!/usr/bin/env python3
"""Freeze or spend one native prefill ticket; replay a sealed decision offline."""
import argparse
import json
from pathlib import Path

import native_prefill_plan as ticket
import native_prefill_result as evidence
import native_study
import native_study_capture
import run_native_parity as parity
import run_native_smoke as smoke


def _panel(h, win, _profile, reference, records):
    def check_prefix(plan, _, bundles):
        return native_study.check(plan['diagnostic'], bundles, plan['bindings'], reference,
                                  grade=False)['difference']

    return parity._capture_panel(h, win, records, protocol=ticket, capture=native_study_capture,
                                 arm_proof=evidence.arm_proof, check_prefix=check_prefix)


def execute(h, run, plan, profile, reference):
    captured, proof = parity._execute_window(h, run, plan, profile, reference,
                                             protocol=ticket, capture_panel=_panel)
    decision = evidence.finalize(run, plan, captured, proof, reference)
    smoke._durable(run/'diagnostic.json', decision)
    return decision


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = parity._commands(cli, after='--after-201', binary=True)
    replay = commands.add_parser('replay')
    replay.add_argument('--run', type=Path, required=True)
    replay.add_argument('--decision-sha256', type=smoke._sha_arg, required=True)
    args = cli.parse_args()
    if args.action == 'replay':
        print(json.dumps(evidence.replay(args.run, args.decision_sha256), sort_keys=True, allow_nan=False))
    else:
        parity._live(args, protocol=ticket, execute=execute, binary_sha=args.binary_sha256)


if __name__ == '__main__':
    main()

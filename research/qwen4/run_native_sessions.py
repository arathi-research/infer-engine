#!/usr/bin/env python3
"""Freeze or spend one native session ticket; replay a sealed decision offline."""
import argparse
import json
from pathlib import Path

import native_session_capture as capture
import native_session_plan as ticket
import native_session_result as evidence
import run_native_parity as parity
import run_native_smoke as smoke


def _panel(h, win, _profile, reference, records):
    def check_prefix(plan, records, bundles):
        return evidence.observe(plan, records, bundles, reference)['difference']

    return parity._capture_panel(h, win, records, protocol=ticket, capture=capture,
                                 arm_proof=evidence.arm_proof, check_prefix=check_prefix)


def execute(h, run, plan, profile, reference):
    captured, proof = parity._execute_window(h, run, plan, profile, reference,
                                             protocol=ticket, capture_panel=_panel)
    decision = evidence.finalize(run, plan, captured, proof, reference)
    smoke._durable(run/'diagnostic.json', decision)
    return evidence.public(decision)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = parity._commands(cli, after='--after-203', binary=True)
    replay = commands.add_parser('replay')
    replay.add_argument('--run', type=Path, required=True)
    replay.add_argument('--decision-sha256', type=smoke._sha_arg, required=True)
    args = cli.parse_args()
    if args.action == 'replay':
        decision = evidence.public(evidence.replay(args.run, args.decision_sha256))
        print(json.dumps(decision, sort_keys=True, allow_nan=False))
    else:
        parity._live(args, protocol=ticket, execute=execute, binary_sha=args.binary_sha256)


if __name__ == '__main__':
    main()

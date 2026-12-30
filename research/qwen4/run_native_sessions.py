#!/usr/bin/env python3
"""Freeze or spend one native session ticket; replay a sealed decision offline."""
import argparse
from functools import partial
import json
from pathlib import Path

import native_session_capture as capture
import native_session_plan as ticket
import native_session_result as evidence
import run_native_parity as parity
import run_native_smoke as smoke


def _panel(h, win, _profile, reference, records, *, protocol=ticket, result=evidence):
    def check_prefix(plan, records, bundles):
        return result.observe(plan, records, bundles, reference)['difference']

    return parity._capture_panel(h, win, records, protocol=protocol, capture=capture,
                                 arm_proof=result.arm_proof, check_prefix=check_prefix)


def execute(h, run, plan, profile, reference, *, protocol=ticket, result=evidence):
    panel = partial(_panel, protocol=protocol, result=result)
    captured, proof = parity._execute_window(h, run, plan, profile, reference,
                                             protocol=protocol, capture_panel=panel)
    decision = result.finalize(run, plan, captured, proof, reference)
    smoke._durable(run/'diagnostic.json', decision)
    return result.public(decision)


def _main(description, after, protocol, result):
    cli = argparse.ArgumentParser(description=description)
    commands = parity._commands(cli, after=after, binary=True)
    replay = commands.add_parser('replay')
    replay.add_argument('--run', type=Path, required=True)
    replay.add_argument('--decision-sha256', type=smoke._sha_arg, required=True)
    args = cli.parse_args()
    if args.action == 'replay':
        decision = result.public(result.replay(args.run, args.decision_sha256))
        print(json.dumps(decision, sort_keys=True, allow_nan=False))
    else:
        launch = partial(execute, protocol=protocol, result=result)
        parity._live(args, protocol=protocol, execute=launch, binary_sha=args.binary_sha256)


def main():
    _main(__doc__, '--after-203', ticket, evidence)


if __name__ == '__main__':
    main()

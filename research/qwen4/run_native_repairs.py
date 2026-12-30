#!/usr/bin/env python3
"""Compare distinct native project repairs against cold replay after public #205."""
import native_repair_plan as ticket
import native_repair_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-205', ticket, evidence)

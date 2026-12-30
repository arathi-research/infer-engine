#!/usr/bin/env python3
"""Measure native checkpoint payback by prefix length and distinct sibling count."""
import native_payback_plan as ticket
import native_payback_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-213', ticket, evidence)

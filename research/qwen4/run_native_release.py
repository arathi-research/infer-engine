#!/usr/bin/env python3
"""Reproduce #221 with matched cold and restored prefixes and fixed prediction positions."""
import native_release_plan as ticket
import native_release_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-221', ticket, evidence)

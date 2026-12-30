#!/usr/bin/env python3
"""Compare fixed GPU expert residency and time to first prediction in the native worker."""
import native_first_plan as ticket
import native_first_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-217', ticket, evidence)

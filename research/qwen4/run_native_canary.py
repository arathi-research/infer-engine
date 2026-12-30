#!/usr/bin/env python3
"""Exercise the local-only native HTTP adapter and replay without a server or grader."""
import native_canary_plan as ticket
import native_canary_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-224', ticket, evidence)

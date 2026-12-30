#!/usr/bin/env python3
"""Compare RAM and device-local recurrent snapshots in the native session worker."""
import native_gdn_plan as ticket
import native_gdn_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-215', ticket, evidence)

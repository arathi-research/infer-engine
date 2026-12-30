#!/usr/bin/env python3
"""Measure retrieval and private append on the retained verifier, not just context allocation."""
import native_long_plan as ticket
import native_long_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-227', ticket, evidence)

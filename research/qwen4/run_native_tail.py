#!/usr/bin/env python3
"""Complete only the absent B1, B2, A2 observations from the split-point experiment."""
import native_tail_plan as ticket
import native_tail_result as evidence
import run_native_sessions as sessions


if __name__ == '__main__':
    sessions._main(__doc__, '--after-223', ticket, evidence)

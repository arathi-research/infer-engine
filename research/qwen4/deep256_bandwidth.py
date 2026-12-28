"""Score the D2D copy witness and logical Q8 projection byte counts.

Copy bandwidth counts one read and one write; logical projection bytes are not
DRAM traffic and neither measure establishes GPU utilization.
"""

import math
import statistics

_COPY_BYTES = 64 * 1024 * 1024
_GUARD = 4096


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a positive finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError("expected a positive finite number") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError("expected a positive finite number")
    return number


def _exact_object(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("unexpected bandwidth fields")
    for key, wanted in expected.items():
        actual = value[key]
        if type(actual) is not type(wanted) or actual != wanted:
            raise ValueError("invalid bandwidth field: " + key)


def _arm(arm):
    if not isinstance(arm, dict) or set(arm) != {
        "version", "copy_bytes", "guard_bytes_per_side", "warmups",
        "copies_per_sample", "time_unit", "pattern", "samples", "validation",
    }:
        raise ValueError("unexpected bandwidth arm")
    _exact_object({k: arm[k] for k in (
        "version", "copy_bytes", "guard_bytes_per_side", "warmups",
        "copies_per_sample", "time_unit", "pattern")}, {
        "version": 1, "copy_bytes": _COPY_BYTES, "guard_bytes_per_side": _GUARD,
        "warmups": 8, "copies_per_sample": 8, "time_unit": "ms", "pattern": "mix32-v1",
    })
    _exact_object(arm["validation"], {
        "source_bytes": _COPY_BYTES, "destination_bytes": _COPY_BYTES,
        "source_guard_bytes": 2 * _GUARD, "destination_guard_bytes": 2 * _GUARD,
        "source_mismatches": 0, "destination_mismatches": 0,
        "source_guard_mismatches": 0, "destination_guard_mismatches": 0,
    })
    samples = arm["samples"]
    if not isinstance(samples, list) or len(samples) != 12:
        raise ValueError("expected 12 bandwidth samples")
    times = [_number(v) for v in samples]
    # ms for eight copies; decimal GB/s counts source reads plus destination writes.
    rates = [2 * _COPY_BYTES * 8 / t / 1e6 for t in times]
    if not all(math.isfinite(v) and v > 0 for v in rates):
        raise ValueError("invalid calculated bandwidth")
    return {"median_read_write_gb_s": statistics.median(rates),
            "min_read_write_gb_s": min(rates), "max_read_write_gb_s": max(rates),
            "sample_count": len(rates)}


def score(frame):
    if not isinstance(frame, dict) or not isinstance(frame.get("bandwidth"), dict):
        raise ValueError("missing bandwidth")
    arms = frame["bandwidth"]
    if set(arms) != {"before", "after"}:
        raise ValueError("expected before and after bandwidth")
    before, after = _arm(arms["before"]), _arm(arms["after"])
    drift = after["median_read_write_gb_s"] / before["median_read_write_gb_s"] - 1
    if not math.isfinite(drift):
        raise ValueError("invalid bandwidth drift")
    return {"before": before, "after": after, "median_drift_fraction": drift,
            "bandwidth_unit": "decimal GB/s", "traffic_accounting": "read+write"}


def projection(n, median_us):
    """Logical bytes for one T=6, K=2048 planar Q8_0 projection graph."""
    if type(n) is not int or n not in (512, 8192):
        raise ValueError("unsupported N")
    elapsed = _number(median_us)
    weights = n * (2048 + (2048 // 32) * 2)
    rate = weights / elapsed / 1000  # bytes/us to decimal GB/s
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid calculated projection bandwidth")
    return {"n": n, "k": 2048, "t": 6, "weight_bytes": weights,
            "input_bytes": 6 * (2048 // 32) * 36,
            "output_bytes": 6 * n * 4,
            "median_us": elapsed, "effective_weight_gb_s": rate,
            "bandwidth_unit": "decimal GB/s",
            "accounting": "logical bytes, not measured DRAM traffic or GPU utilization"}

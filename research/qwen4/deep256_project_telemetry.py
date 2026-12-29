"""Public policy sources and repair fixtures for a telemetry pipeline."""

FILES = {
    'ingest.py': '''# Time is expressed in seconds throughout the pipeline.
INGEST_BATCH_LIMIT = 400
INGEST_RETRY_LIMIT = 3
INGEST_RETRY_DELAY_SECONDS = 5
INGEST_MAX_AGE_SECONDS = 900
''',
    'severity.py': '''# Failure counts at or above this level need attention.
ALERT_FAILURE_LIMIT = 5
ALERT_CLEAR_COUNT = 0
ALERT_MIN_SAMPLES = 20
ALERT_SNOOZE_SECONDS = 120
''',
    'buckets.py': '''# Fixed-width event-time rollups.
ROLLUP_BUCKET_SECONDS = 60
ROLLUP_MAX_BUCKETS = 120
ROLLUP_MIN_SAMPLES = 1
ROLLUP_RETENTION_HOURS = 24
''',
    'intervals.py': '''# The base cadence used by downstream monitoring.
POLL_PERIOD_SECONDS = 15
HEARTBEAT_PERIOD_SECONDS = 30
CLOCK_SKEW_SECONDS = 2
CHECK_JITTER_SECONDS = 3
''',
    'freshness.py': '''# Grace is a multiple of the polling cadence.
STALE_AFTER_SECONDS = POLL_PERIOD_SECONDS * 4
RECOVER_AFTER_SECONDS = POLL_PERIOD_SECONDS * 2
''',
    'capacity.py': '''# Limits for the failure-delivery queue.
QUEUE_PAGE_SIZE = 25
QUEUE_ACK_SECONDS = 30
QUEUE_RETRY_COUNT = 4
QUEUE_SHARD_COUNT = 8
''',
    'backlog.py': '''# A full set of pages is the warning threshold.
BACKLOG_WARN_COUNT = QUEUE_PAGE_SIZE * 4
BACKLOG_CRITICAL_COUNT = QUEUE_PAGE_SIZE * 8
''',
    'delivery.py': '''# Alert delivery policy.
DELIVERY_TIMEOUT_SECONDS = 10
DELIVERY_RETRY_SECONDS = 20
DELIVERY_ATTEMPTS = 3
DELIVERY_MAX_RECIPIENTS = 16
''',
}

PROBLEMS = (
    (
        'group_failures',
        'events is a list of [service, failed] pairs, where service is a nonempty string and failed is a boolean. Return a JSON list of [service, failure_count] for services with at least one failure, sorted by service ascending. Count each failed event, ignore successful events, and do not mutate the input. Empty input returns [].',
        '''def group_failures(events):
    counts = {}
    for service, failed in events:
        if failed:
            counts[service] = counts.get(service, 0) + 1
    return [[service, counts[service]] for service in sorted(counts)]
''',
        '''def group_failures(events):
    counts = {}
    for service, failed in events:
        counts[service] = counts.get(service, 0) + 1
    return [[service, counts[service]] for service in sorted(counts)]
''',
        (([[['b', True], ['a', False], ['b', False]]], [['b', 1]]),
         ([[['z', True], ['a', True]]], [['a', 1], ['z', 1]]),
         ([[['a', False]]], []),
         ([[]], [])),
        (([[['c', True], ['c', False], ['b', True]]], [['b', 1], ['c', 1]]),
         ([[['x', True], ['x', True], ['x', True]]], [['x', 3]]),
         ([[['a', False], ['b', False], ['b', True]]], [['b', 1]])),
        '''def group_failures(events):
    counts = {}
    for service, failed in events:
        if failed:
            counts[service] = 1
    return [[service, counts[service]] for service in sorted(counts)]
''',
    ),
    (
        'incident_windows',
        'times is a list of nonnegative integer seconds, possibly unsorted and with duplicates; gap is a nonnegative integer. Sort times and group consecutive timestamps when their difference is at most gap. Return a JSON list of [first, last, count] for each group in ascending time order. Empty input returns []. Do not mutate times.',
        '''def incident_windows(times, gap):
    result = []
    for t in sorted(times):
        if result and t - result[-1][1] <= gap:
            result[-1][1] = t
            result[-1][2] += 1
        else:
            result.append([t, t, 1])
    return result
''',
        '''def incident_windows(times, gap):
    return [[t, t, 1] for t in sorted(times)]
''',
        (([[1, 2, 8], 2], [[1, 2, 2], [8, 8, 1]]),
         ([[5, 1, 3], 3], [[1, 5, 3]]),
         ([[], 4], []),
         ([[9, 2], 1], [[2, 2, 1], [9, 9, 1]])),
        (([[4, 4], 0], [[4, 4, 2]]),
         ([[1, 3, 5], 2], [[1, 5, 3]]),
         ([[0, 7, 14], 7], [[0, 14, 3]])),
        '''def incident_windows(times, gap):
    result = []
    for t in sorted(times):
        if result and t - result[-1][1] < gap:
            result[-1][1] = t
            result[-1][2] += 1
        else:
            result.append([t, t, 1])
    return result
''',
    ),
    (
        'alert_services',
        'counts is a list of [service, count] with unique nonempty service strings and nonnegative integer counts. Return the service strings whose count is at least ALERT_FAILURE_LIMIT, sorted ascending. An empty input returns []. Do not mutate counts.',
        '''def alert_services(counts):
    return sorted([service for service, count in counts if count >= 5])
''',
        '''def alert_services(counts):
    return sorted([service for service, count in counts if count >= 3])
''',
        (([[['b', 6], ['a', 4]]], ['b']),
         ([[['c', 9], ['a', 7]]], ['a', 'c']),
         ([[['x', 0]]], []),
         ([[]], [])),
        (([[['x', 5]]], ['x']),
         ([[['a', 4], ['b', 5]]], ['b']),
         ([[['z', 5], ['y', 5]]], ['y', 'z'])),
        '''def alert_services(counts):
    return sorted([service for service, count in counts if count > 5])
''',
    ),
    (
        'rollup_failures',
        'times is a list of nonnegative integer event seconds, including duplicates. Group by floor division by ROLLUP_BUCKET_SECONDS; return a JSON list of [bucket_start_second, event_count] sorted by bucket start. Empty input returns []. Do not mutate times.',
        '''def rollup_failures(times):
    counts = {}
    for t in times:
        start = (t // 60) * 60
        counts[start] = counts.get(start, 0) + 1
    return [[start, counts[start]] for start in sorted(counts)]
''',
        '''def rollup_failures(times):
    counts = {}
    for t in times:
        start = (t // 30) * 30
        counts[start] = counts.get(start, 0) + 1
    return [[start, counts[start]] for start in sorted(counts)]
''',
        (([[1, 35, 61, 62]], [[0, 2], [60, 2]]),
         ([[121, 2]], [[0, 1], [120, 1]]),
         ([[]], []),
         ([[5, 5]], [[0, 2]])),
        (([[60]], [[60, 1]]),
         ([[0, 59, 60]], [[0, 2], [60, 1]]),
         ([[120, 119]], [[60, 1], [120, 1]])),
        '''def rollup_failures(times):
    counts = {}
    for t in times:
        start = ((t - 1) // 60) * 60 if t else 0
        counts[start] = counts.get(start, 0) + 1
    return [[start, counts[start]] for start in sorted(counts)]
''',
    ),
    (
        'stale_sources',
        'now is a nonnegative integer second. readings is a list of [source, last_second] with unique nonempty source strings and integers between zero and now inclusive. Return source strings sorted ascending if now minus last_second is at least STALE_AFTER_SECONDS. Empty input returns []. Do not mutate readings.',
        '''def stale_sources(now, readings):
    return sorted([source for source, last in readings if now - last >= 60])
''',
        '''def stale_sources(now, readings):
    return sorted([source for source, last in readings if now - last >= 30])
''',
        (([100, [['b', 39], ['a', 99]]], ['b']),
         ([200, [['z', 100], ['a', 110]]], ['a', 'z']),
         ([40, [['x', 0]]], []),
         ([100, []], [])),
        (([60, [['x', 0]]], ['x']),
         ([90, [['b', 30], ['a', 31]]], ['b']),
         ([100, [['z', 40], ['a', 40]]], ['a', 'z'])),
        '''def stale_sources(now, readings):
    return sorted([source for source, last in readings if now - last > 60])
''',
    ),
    (
        'backlogged_queues',
        'queues is a list of [queue, pending, inflight] triples with unique nonempty queue strings and nonnegative integer counts. Return queue strings sorted ascending when pending plus inflight is at least BACKLOG_WARN_COUNT. Empty input returns []. Do not mutate queues.',
        '''def backlogged_queues(queues):
    return sorted([queue for queue, pending, inflight in queues if pending + inflight >= 100])
''',
        '''def backlogged_queues(queues):
    return sorted([queue for queue, pending, inflight in queues if pending + inflight >= 50])
''',
        (([[['b', 80, 21], ['a', 55, 3]]], ['b']),
         ([[['z', 101, 0], ['a', 0, 102]]], ['a', 'z']),
         ([[['q', 2, 3]]], []),
         ([[]], [])),
        (([[['q', 99, 1]]], ['q']),
         ([[['b', 50, 50], ['a', 99, 0]]], ['b']),
         ([[['z', 0, 100], ['a', 100, 0]]], ['a', 'z'])),
        '''def backlogged_queues(queues):
    return sorted([queue for queue, pending, inflight in queues if pending + inflight > 100])
''',
    ),
)

REQUIRED = {
    'group_failures': (),
    'incident_windows': (),
    'alert_services': ('severity.py',),
    'rollup_failures': ('buckets.py',),
    'stale_sources': ('intervals.py', 'freshness.py'),
    'backlogged_queues': ('capacity.py', 'backlog.py'),
}

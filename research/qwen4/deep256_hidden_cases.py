"""Held-out JSON arguments and independent repair oracles."""


def _walls():
    def args(*spans, start=1e-7, end=1.4e-7):
        return [dict(start=start, end=end, guard=dict(grant_deferrals=[
            dict(start_ns=a, end_ns=b) for a, b in spans]))]

    bad = ValueError('invalid fence deferral')
    return (
        (args((130, 160), (91, 110), (5, 90)), .5),
        (args((124, 132), (101, 129), (115, 115), (106, 120)), .775),
        (args((100, 150), (100, 105), (120, 139)), 1.0),
        (args((102, 106), (108, 112), (106, 108), (130, 131)), .275),
        (args((101, 104), start=1.008e-7, end=1.104e-7), 1 / 3),
        (args((12, 23), (25, 80), (140, 155)), 0.0),
        (args((100, 140), (150, 149)), bad),
        (args((-3, 5), (115, 120)), bad),
        (args((1, True)), bad),
        (args((155.0, 160)), bad),
    )


def _metrics():
    def expected(medians, n, gain, noise, above, secondary):
        return dict(medians=medians, n=n, worst_gain=gain, noise=noise,
                    above_noise=above, secondary_ok=secondary)

    return (
        (['tokens_s_avg', [[9, 3, 4], [12, 1, 25], [7, 8, 13]]],
         expected([4, 12, 8], 3, .5, 1.0, False, True)),
        (['elapsed_s', [[1, 7], [1, 3], [4, 12]]],
         expected([4.0, 2.0, 8.0], 2, 1.0, 1.0, False, True)),
        (['queue_s', [[16], [1], [8]]], expected([16, 1, 8], 1, 7.0, 1.0, True, True)),
        (['startup_s', [[2], [4], [8]]], expected([2, 4, 8], 1, -.5, 3.0, False, False)),
        (['throughput', [[200], [194], [100]]], expected([200, 194, 100], 1, .97 - 1, 1.0, False, True)),
        (['throughput', [[100], [193], [200]]], expected([100, 193, 200], 1, .965 - 1, 1.0, False, False)),
        (['decode_tps', [[200], [202], [200]]], expected([200, 202, 200], 1, 1.01 - 1, 0.0, False, True)),
        (['decode_tps', [[2.0], [8.5], [4.0]]], expected([2.0, 8.5, 4.0], 1, 1.125, 1.0, True, True)),
    )


def _availability():
    empty = dict(actual_preset=None, picker_busy=None, switch_error_present=None, locks_free=None,
                 boot_unchanged=None, owned_work_drained=None, observer_stopped=None, restored=None,
                 first_guard_failure=None, reason=None)
    unknown = dict(empty, picker_status_observed=False, picker_idle=None, picker_available=None)
    ready = dict(actual_preset='local', picker_busy=False, switch_error_present=False, restored=True)
    idle = dict(empty, **ready, picker_status_observed=True, picker_idle=True, picker_available=None)
    unavailable = dict(idle, picker_idle=False, picker_available=False)
    proof = dict(answer='7')
    return (
        ([dict(picker_busy=True, first_guard_failure='timeout', locks_free=False)],
         dict(unknown, picker_busy=True, first_guard_failure='timeout', locks_free=False)),
        ([dict(actual_preset=None, picker_busy=False, switch_error_present=False, restored=False)],
         dict(unknown, picker_busy=False, switch_error_present=False, restored=False)),
        ([dict(restored=True, verified_answer=proof, picker_available=True, reason='no probe')],
         dict(unknown, restored=True, reason='no probe')),
        ([dict(ready, picker_busy=0, verified_answer=proof)], dict(unavailable, picker_busy=0)),
        ([dict(ready, switch_error_present=None, verified_answer=proof)], dict(unavailable, switch_error_present=None)),
        ([dict(ready, restored=1, verified_answer=proof)], dict(idle, restored=1)),
        ([dict(ready, verified_answer=dict(answer='7 '))], idle),
        ([dict(ready, verified_answer=None)], idle),
        ([dict(ready, actual_preset='', verified_answer=proof, observer_stopped=True, extra='ignored')],
         dict(idle, actual_preset='', picker_available=True, observer_stopped=True)),
    )


def _writers():
    def job(start, delay, passed=True, correct=True):
        metrics = dict(permit_wait_s=dict(gpu=.25, check=0))
        if delay is not None:
            metrics['first_writer_content_s'] = delay
        return dict(start=start, metrics=metrics, passed=passed, files_correct=correct, worker_cpu_s=1,
                    intervals=[dict(kind='writer', start=start, end=start + 2),
                               dict(kind='check', start=start + 2, end=start + 2.5)])

    def batch(seed, start, warm, **jobs):
        return dict(seed=seed, start=start, end=start + warm, warm_s=warm, jobs=jobs,
                    preparation_to_verdict_s=warm + 5, selection=dict(selection_to_answer_s=2),
                    guard=dict(resources=dict(peak=42), slot_proof=dict(processing_ids=[3, 1]),
                               grant_deferrals=[dict(start_ns=1000000000, end_ns=102000000000)]))

    a = batch(11, 100, 8, late=job(104, 0))
    b = batch(14, 200, 12, late=job(205, .25), early=job(201, 1.5, False, False))
    c = batch(12, 300, 16, silent=job(300, None, False), delayed=job(309, 1, False, False))
    d = batch(13, 400, 20, silent=job(401, None, False, False))
    e = batch(15, 500, 24, instant=job(500, 0))

    single = dict(seed=11, warm_s=8, preparation_to_verdict_s=13, first_writer_content_s=4,
                  time_to_warm_answer_s=2, observed_processing_ids=[3, 1], blocked_wall_fraction=.25,
                  resources=dict(peak=42), interval_seconds=dict(writer=2, file=0, check=.5, judge=0),
                  worker_cpu_seconds=1, permit_wait_seconds=dict(gpu=.25, check=0))
    pair = dict(single, seed=14, warm_s=12, preparation_to_verdict_s=17, first_writer_content_s=2.5,
                blocked_wall_fraction=0.0, interval_seconds=dict(writer=4, file=0, check=1.0, judge=0),
                worker_cpu_seconds=2, permit_wait_seconds=dict(gpu=.5, check=0))
    delayed = dict(pair, seed=12, warm_s=16, preparation_to_verdict_s=21, first_writer_content_s=10)
    silent = dict(single, seed=13, warm_s=20, preparation_to_verdict_s=25, first_writer_content_s=None,
                  blocked_wall_fraction=0.0)
    instant = dict(silent, seed=15, warm_s=24, preparation_to_verdict_s=29, first_writer_content_s=0)

    def expected(batches, solves, correct, valid, warm, per_solve, first):
        return dict(verified_solves=solves, files_correct=correct, valid_instances=valid, planned_instances=8,
                    eligible_batches=len(batches), median_warm_s=warm, seconds_per_verified_solve=per_solve,
                    median_time_to_first_writer_content_s=first, batches=batches)

    return (
        ([[a], 8], expected([single], 1, 1, 1, 8, 8.0, 4)),
        ([[b], 8], expected([pair], 1, 1, 2, 12, 12.0, 2.5)),
        ([[c], 8], expected([delayed], 0, 1, 2, 16, None, 10)),
        ([[d], 8], expected([silent], 0, 0, 1, 20, None, None)),
        ([[b, d, a], 8], expected([pair, silent, single], 2, 2, 4, 12, 20.0, 3.25)),
        ([[c, e, a, d], 8], expected([delayed, instant, single, silent], 2, 3, 5, 18.0, 34.0, 4)),
        ([[a, c, e, b, d], 8], expected([single, delayed, instant, pair, silent], 3, 4, 7, 16, 80 / 3, 3.25)),
    )


CASES = {
    'deferred-wall': _walls(),
    'bracket-metric': _metrics(),
    'picker-availability': _availability(),
    'first-writer-latency': _writers(),
}

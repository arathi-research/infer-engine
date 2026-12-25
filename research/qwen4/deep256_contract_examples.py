"""Fixed public retry examples. Only EXAMPLES is ever passed to the prompt builder."""
from functools import lru_cache
import json

import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_repairs as repairs


EXAMPLES = {
    'deferred-wall': (
        'Worked example: warm wall [200, 300] ns. Deferrals [210, 270], [220, 230], [250, 290] ns. '
        'The nested second interval adds nothing. Coverage still reaches 270, so the third adds only '
        '20 ns. The union covers 80 of 100 ns: return 0.8.'),
    'first-writer-latency': (
        'Worked example: one batch starts at 40 s. Job A starts at 41 s and reports 3 s delay. '
        'Job B starts at 46 s and reports zero delay. Their content arrives at 44 and 46 s. '
        'The batch first_writer_content_s and median_time_to_first_writer_content_s are both 4 s, '
        'not zero. The delay field lives inside each job’s metrics; start is on the job itself.'),
    'shipment_route': (
        'Worked example: ready 10, transfer 2. Legs [p, Pier, Hill, 10, 12], [q, Hill, Hub, 14, 16], '
        '[r, Pier, Hub, 11, 19], [s, Hub, Lake, 21, 28]. Both approaches to Hub can board s. '
        'For Pier to Lake return {"arrival": 28, "trips": ["r", "s"]}. Reaching Hub earlier '
        'does not improve the final arrival and costs a trip.'),
}

# Independent evaluation only. None of these legs appear in the worked example.
_ROUTE_CASES = (
    (['Oak', 'Bay', 2, 1, [['xy', 'Elm', 'Bay', 12, 17], ['zb', 'Oak', 'Elm', 3, 5],
                           ['la', 'Oak', 'Elm', 6, 11]]], dict(arrival=17, trips=['la', 'xy'])),
    (['Oak', 'Bay', 0, 3, [['a', 'Oak', 'Elm', 4, 10], ['b', 'Oak', 'Elm', 1, 8],
                           ['c', 'Elm', 'Bay', 11, 13]]], dict(arrival=13, trips=['b', 'c'])),
    (['Fir', 'Ash', 6, 0, [['end', 'Yew', 'Ash', 9, 12], ['via', 'Fir', 'Yew', 6, 9],
                           ['direct', 'Fir', 'Ash', 6, 13]]], dict(arrival=12, trips=['via', 'end'])),
    (['Fir', 'Ash', 6, 1, [['skip', 'Fir', 'Yew', 5, 7], ['end', 'Yew', 'Ash', 9, 12]]], None),
    (['Fir', 'Fir', 6, -1, []], ValueError('invalid timetable')),
)


def _public_cases():
    wall = dict(start=2e-7, end=3e-7, guard=dict(grant_deferrals=[
        dict(start_ns=a, end_ns=b) for a, b in ((210, 270), (220, 230), (250, 290))]))

    def job(start, delay):
        return dict(start=start, metrics=dict(first_writer_content_s=delay, permit_wait_s=dict(gpu=0, check=0)),
                    intervals=[], passed=True, files_correct=1, worker_cpu_s=1)

    batch = dict(start=40, end=50, jobs=dict(A=job(41, 3), B=job(46, 0)), warm_s=10, seed=19,
                 preparation_to_verdict_s=11, selection=dict(selection_to_answer_s=2),
                 guard=dict(grant_deferrals=[], resources={}))
    reading = dict(seed=19, warm_s=10, preparation_to_verdict_s=11, first_writer_content_s=4,
                   time_to_warm_answer_s=2, observed_processing_ids=None, blocked_wall_fraction=0.0,
                   resources={}, interval_seconds=dict(writer=0, file=0, check=0, judge=0),
                   worker_cpu_seconds=2, permit_wait_seconds=dict(gpu=0, check=0))
    summary = dict(verified_solves=2, files_correct=2, valid_instances=2, planned_instances=2,
                   eligible_batches=1, median_warm_s=10, seconds_per_verified_solve=5.0,
                   median_time_to_first_writer_content_s=4, batches=[reading])
    legs = [['p', 'Pier', 'Hill', 10, 12], ['q', 'Hill', 'Hub', 14, 16],
            ['r', 'Pier', 'Hub', 11, 19], ['s', 'Hub', 'Lake', 21, 28]]
    return {'deferred-wall': ([wall], .8), 'first-writer-latency': ([[batch], 2], summary),
            'shipment_route': (['Pier', 'Lake', 10, 2, legs], dict(arrival=28, trips=['r', 's']))}


def _fixture(base, cases):
    suite = json.loads(base.cases)
    p.need(not any(args in suite['inputs'] for args, _ in cases), 'repeated grading input')
    return audit._suite(base.task, base.gold, base.broken, suite['helpers'], cases)


@lru_cache(maxsize=1)
def route_holdouts():
    return {'shipment_route': _fixture(audit.suites()[1]['shipment_route'], _ROUTE_CASES)}


def preflight():
    hidden, extra = audit.suites()
    private = hidden | route_holdouts()
    public = _public_cases()
    p.need(public.keys() == EXAMPLES.keys(), 'incomplete worked examples')
    controls = dict(route_holdouts=private['shipment_route'])
    for name, case in public.items():
        base = extra[name] if name in extra else repairs._fixtures(True)[name]
        p.need(case[0] not in json.loads(private[name].cases)['inputs'], 'example overlaps holdout')
        controls[name] = _fixture(base, [case])
    receipts = {}
    for name, fixture in controls.items():
        good, bad = (audit.check(fixture, f'```python\n{code}\n```') for code in (fixture.gold, fixture.broken))
        p.need(good['ok'] and bad == dict(ok=False, reason=repairs.MISMATCH), 'example control failed: ' + name)
        receipts[name] = dict(inputs=repairs._sha(fixture.cases), outputs=fixture.outputs_sha256,
                              cases=len(json.loads(fixture.cases)['inputs']))
    return dict(examples=p.digest(EXAMPLES), controls=receipts)

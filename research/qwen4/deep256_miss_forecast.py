"""One-visit CPU read-ahead on fixed #49 routes. Bytes model full staging, not latency."""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from deep256_panel import need
from deep256_route_stream import batches

BLOB = 1_703_936


@dataclass
class _Forecast:
    true_cpu_jobs: int = 0
    covered_cpu_rows: int = 0
    absent_targets: int = 0
    gpu_targets: int = 0
    no_target_cpu_jobs: int = 0
    no_target_cpu_rows: int = 0

    def record(self, target, match, cpu_jobs, cpu_rows):
        if target is None:
            self.no_target_cpu_jobs += cpu_jobs
            self.no_target_cpu_rows += cpu_rows
        elif match is None:
            self.absent_targets += 1
        elif match[2]:
            self.gpu_targets += 1
        else:
            self.true_cpu_jobs += 1
            self.covered_cpu_rows += match[1]

    def report(self, visits, jobs, rows):
        wrong = self.absent_targets + self.gpu_targets
        predictions = self.true_cpu_jobs + wrong
        return dict(predictions=predictions, true_cpu_jobs=self.true_cpu_jobs,
                    covered_cpu_rows=self.covered_cpu_rows, wrong_targets=wrong,
                    absent_targets=self.absent_targets, gpu_targets=self.gpu_targets,
                    no_target_visits=visits-predictions, no_target_cpu_jobs=self.no_target_cpu_jobs,
                    no_target_cpu_rows=self.no_target_cpu_rows,
                    staging_bytes=predictions*BLOB, unused_bytes=wrong*BLOB,
                    precision=self.true_cpu_jobs/predictions if predictions else None,
                    cpu_job_coverage=self.true_cpu_jobs/jobs if jobs else None,
                    cpu_row_coverage=self.covered_cpu_rows/rows if rows else None)


def _stratum(writers, expected):
    previous_miss, naive = _Forecast(), _Forecast()
    count = visits = cpu_jobs = cpu_rows = 0
    for writer in writers:
        count += 1
        prior = [(None, None)] * 40
        for layer, jobs in writer:
            # Score only targets fixed at the preceding physical visit to this layer.
            miss, any_job = prior[layer]
            miss_match = any_match = None
            next_miss = next_any = None
            miss_width = any_width = 0
            n = rows = 0
            for job in jobs:
                expert, width, hit = job
                if expert == miss:
                    miss_match = job
                if expert == any_job:
                    any_match = job
                # Strict comparisons retain the first recorded job on a tie.
                if width > any_width:
                    next_any, any_width = expert, width
                if not hit:
                    n += 1
                    rows += width
                    if width > miss_width:
                        next_miss, miss_width = expert, width
            previous_miss.record(miss, miss_match, n, rows)
            naive.record(any_job, any_match, n, rows)
            prior[layer] = next_miss, next_any  # An all-hit visit clears the CPU target.
            visits += 1
            cpu_jobs += n
            cpu_rows += rows
    need(count == expected, 'incomplete forecast writer roster')
    baseline = _Forecast(no_target_cpu_jobs=cpu_jobs, no_target_cpu_rows=cpu_rows)
    candidate = previous_miss.report(visits, cpu_jobs, cpu_rows)
    useful = previous_miss.true_cpu_jobs
    return dict(writers=count, visits=visits, cpu_jobs=cpu_jobs, cpu_rows=cpu_rows,
                previous_miss=candidate, naive=naive.report(visits, cpu_jobs, cpu_rows),
                no_prefetch=baseline.report(visits, cpu_jobs, cpu_rows),
                screen=(2*useful >= candidate['predictions'] and 10*useful >= cpu_jobs
                        and useful > naive.true_cpu_jobs))


def _analyze(writers):
    writers = iter(writers)
    original = _stratum(islice(writers, 16), 16)
    transfer = _stratum(writers, 6)  # Exhaust the authenticated stream, including its final checks.
    return dict(expert_bytes=BLOB, strata=dict(original=original, transfer=transfer),
                screen=original['screen'] and transfer['screen'])


def study(source: Path) -> dict:
    return _analyze(batches(source))

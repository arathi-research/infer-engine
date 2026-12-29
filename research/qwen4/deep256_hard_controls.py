"""Bind independent multi-rule repairs and qualify their isolated graders."""
from functools import lru_cache
from pathlib import Path

import deep256_hard_dispatch as dispatch
import deep256_hard_settlement as settlement
from deep256_panel import digest, need
import deep256_repair_power as power
import deep256_repairs as repairs


_PANELS = {'dispatch': dispatch, 'settlement': settlement}
_LOADED = {domain: repairs._sha(Path(module.__file__).read_bytes()) for domain, module in _PANELS.items()}


def _build(problems):
    previous = {record.primary.task.name for group in power.suites().values() for record in group}
    groups = {}
    need(tuple(problems) == tuple(_PANELS), 'different hard domains')
    for domain, entries in problems.items():
        need(type(entries) is tuple and len(entries) == 6, 'incomplete hard panel')
        names = {entry[0] for entry in entries}
        need(len(names) == 6 and names.isdisjoint(previous), 'repeated repair subject')
        groups[domain] = tuple(power._fixture(entry[0], entry) for entry in entries)
        previous.update(names)
    return groups


@lru_cache(maxsize=1)
def suites():
    return _build({domain: module.PROBLEMS for domain, module in _PANELS.items()})


def manifest(source: Path):
    need(source.resolve() == Path(__file__).resolve().parent, 'wrong hard panel source')
    plan = []
    for domain, records in suites().items():
        path = source / f'deep256_hard_{domain}.py'
        need(path.resolve() == Path(_PANELS[domain].__file__).resolve() and
             repairs._sha(path.read_bytes()) == _LOADED[domain], 'hard panel source drift')
        for record in records:
            task = record.primary.task
            checks = [(repairs._sha(f.cases), f.outputs_sha256) for f in (record.primary, record.holdout)]
            plan.append((domain, task.name, digest(task.prompt), record.primary.source_sha256,
                         digest(record.near_miss), checks))
    return dict(plan_sha256=digest(plan), source_sha256=_LOADED.copy())


def study(source: Path) -> dict:
    frozen = manifest(source)
    domains, rows = {}, []
    for domain, group in suites().items():
        grades = [power.grade_fixture(record) for record in group]
        domains[domain] = dict(primary_cases=sum(r.primary_count for r in group),
                               holdout_cases=sum(r.holdout_count for r in group), **power._summary(grades))
        rows.extend(grades)
    return dict(**frozen, domains=domains, **power._summary(rows))

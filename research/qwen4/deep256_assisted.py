"""Replay archived 240K holdouts on CPU. No inference, generated code execution or raw score changes."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import deep256_examples as examples
import deep256_panel as p


def replay(arm):
    result = json.loads((arm / 'result.json').read_text())
    tasks = p._holdouts()
    samples = [s for s in result['samples'] if s['name'].startswith('holdout-')]
    p.need(result['safety_ok'] and len(samples) == len(tasks)
           and {s['name'][8:] for s in samples} == tasks.keys(), 'incomplete or unsafe arm')
    replies = examples.replies(arm, result, tasks)
    rows = []
    for sample in samples:
        name = sample['name'][8:]
        task = tasks[name]
        raw = replies[name]
        inputs = task[3][:32]
        # Only the public signature and ordered inputs cross the adapter boundary.
        start = perf_counter_ns()
        try:
            assisted = examples.assist(raw, name, task[1], inputs)
        except p.Invalid:
            assisted = None
        elapsed = (perf_counter_ns() - start) / 1e6
        solved, detail = p.grade_holdout(raw, task)
        p.need(sample['finish'] == 'stop' and sample['cached_tokens'] >= 220000
               and sample['correct'] is solved and result['holdouts'][name]['solved'] is solved
               and sample['semantic'] == detail, 'raw receipt mismatch')
        entry = dict(name=name, raw=solved, assisted=False, rejected=assisted is None,
                     checks=detail.get('passed', 0), raw_pairs=0, assisted_pairs=0,
                     adapter_ms=elapsed, wall_ms=1000 * sample['wall_s'], raw_sha256=p.digest(raw))
        rows.append(entry)
        try:
            before, original = examples._parse(raw, name, inputs)
        except p.Invalid:
            p.need(assisted is None, 'invalid input table accepted')
            continue
        expected = p._expected(task)
        entry['raw_pairs'] = sum(a == b for a, b in zip(original, expected))
        if assisted is None:
            continue
        after, generated = examples._parse(assisted, name, inputs)
        ok, check = p.grade_holdout(assisted, task)
        p.need(before[1] == after[1] and before[4] == after[4]
               and check.get('outputs_sha256') == detail.get('outputs_sha256'), 'changed function')
        entry.update(assisted=ok, assisted_sha256=p.digest(assisted),
                     assisted_pairs=sum(a == b for a, b in zip(generated, expected)))
    overhead = median(r['adapter_ms'] / r['wall_ms'] for r in rows)
    totals = {key: sum(r[key] for r in rows) for key in ('raw', 'assisted', 'checks', 'raw_pairs', 'assisted_pairs')}
    passed = (totals['assisted'] > totals['raw'] and overhead < .03
              and all(not r['rejected'] and (not r['raw'] or r['assisted']) for r in rows))
    return dict(arm=arm.name, fixtures=result['fixtures_sha256'], tasks=rows, **totals, passed=passed,
                median_ms=median(r['adapter_ms'] for r in rows), median_fraction=overhead)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', type=Path)
    results = [replay(arm) for arm in parser.parse_args().arms]
    p.need(len({r['fixtures'] for r in results}) == 1, 'fixture drift')
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(r['passed'] for r in results) else 1)

"""Read finalized epoch aggregate evidence without exposing private receipts."""
import os
import re
from pathlib import Path

from campaigns import EvidenceError, _journal, _number, _object, _open_dir, _read, _summary

_WORKFLOW = {
    'tasks': 'Quality total', 'solved': 'Quality passed',
    'first_pass': 'First-pass solved', 'seconds': 'Wall (s)',
    'verified_per_hour': 'Verified repairs per hour', 'retries': 'Retries',
    'checks_s': 'Checks (s)', 'reviewer_s': 'Reviewer (s)', 'retry_s': 'Retry (s)',
}


def _doc(fd, path):
    return _object(_read(fd, path))


def _optional(fd, path):
    try:
        return _doc(fd, path)
    except FileNotFoundError:
        return None


def _metrics(row, summary, keys):
    if isinstance(summary, dict):
        for key, label in keys.items():
            value = _number(summary.get(key))
            if value is not None and (label not in ('Quality passed', 'Quality total', 'First-pass solved', 'Retries', 'Compared pairs', 'Disagreeing pairs') or type(value) is int):
                row[label] = value
    return row


def _base(experiment, arm=None, decision=None):
    row = {'Experiment': experiment, 'Comparison': 1, 'Recovery': 'Restored'}
    if arm is not None:
        row['Arm'] = arm
    if decision is not None:
        row['Decision'] = decision
    return row


def _read_epoch(fd, journal, decision):
    if not journal or next((e.get('event') for e in reversed(journal)
                            if e.get('event') in ('restored', 'return-blocked')), None) != 'restored':
        return []
    if decision is None or decision.get('restored') is not True:
        return []

    rows = []
    comparisons = decision.get('comparisons')
    if isinstance(comparisons, dict) and all(isinstance(comparisons.get(k), list)
                                              for k in ('targeted', 'rescue', 'reviewer_increment')):
        for entry in journal:
            if entry.get('event') != 'measured':
                continue
            match = re.fullmatch(r'(\d{3})-(direct|targeted|rescue)', str(entry.get('arm', '')))
            if not match or not isinstance(entry.get('summary'), dict):
                continue
            row = _base('Failure-only review', match[2].title())
            row['Batch'] = int(match[1])
            rows.append(_metrics(row, entry['summary'], _WORKFLOW))
        return rows

    if isinstance(decision.get('decisions'), list):
        decisions = decision['decisions']
        if len(decisions) != 1 or not isinstance(decisions[0], dict) or type(decisions[0].get('passed')) is not bool:
            return []
        verdict = 'Recorded pass' if decisions[0]['passed'] else 'Recorded fail'
        for entry in journal:
            if entry.get('event') != 'measured':
                continue
            match = re.fullmatch(r'\d{3}-wave164-(A1|B|A2)', str(entry.get('arm', '')))
            if not match or not isinstance(entry.get('summary'), dict):
                continue
            row = _base('Wave164 qualification', match[1], verdict)
            _summary(row, {'summary': entry['summary']})
            _metrics(row, entry['summary'], {'continuation_240k_decode_tps': 'Decode (tok/s)',
                                             'continuation_240k_ttft_s': 'TTFT (s)'})
            _metrics(row, entry, {'min_mib': 'Minimum free VRAM (MiB)'})
            rows.append(row)
        return rows

    if all(isinstance(decision.get(k), dict) and type(decision[k].get('passed')) is bool
           for k in ('selective_first', 'selective_second', 'fused')):
        verdicts = {'002-selective': decision['selective_first']['passed'],
                    '003-fused': decision['fused']['passed'],
                    '004-selective': decision['selective_second']['passed']}
        for entry in journal:
            arm = entry.get('arm')
            if entry.get('event') != 'measured' or arm not in ('001-stock', '002-selective', '003-fused', '004-selective', '005-stock'):
                continue
            result = _optional(fd, 'comparison/' + arm + '/result.json')
            if result is None:
                continue
            summary = entry.get('summary')
            if not isinstance(summary, dict):
                continue
            for policy in ('direct', 'review'):
                if not isinstance(summary.get(policy), dict):
                    continue
                verdict = verdicts.get(arm)
                row = _base('Kernel and repair workflow', arm[4:].title(),
                            None if verdict is None else ('Recorded pass' if verdict else 'Recorded fail'))
                row.update({'Batch': int(arm[:3]), 'Policy': policy.title()})
                _metrics(row, summary[policy], _WORKFLOW)
                _metrics(row, result.get('long'), {'median_tps': 'Decode (tok/s)', 'median_s': '240K continuation wall (s)'})
                _metrics(row, result, {'gpu_free_min_mib': 'Minimum free VRAM (MiB)'})
                rows.append(row)
        return rows

    if type(decision.get('stabilization_signal')) is bool:
        verdict = 'Stabilization signal' if decision['stabilization_signal'] else 'No stabilization signal'
        for entry in journal:
            arm = entry.get('arm')
            if entry.get('event') != 'measured' or arm not in ('A1', 'B', 'A2'):
                continue
            summary = entry.get('summary')
            if not isinstance(summary, dict):
                continue
            result = _optional(fd, 'comparison/' + arm + '/result.json')
            for category in ('aligned', 'writer', 'retry'):
                if not isinstance(summary.get(category), dict):
                    continue
                row = _base('Repeatability isolation', arm, verdict)
                row['Policy'] = category.title()
                if result and isinstance(result.get('rows'), list):
                    count = sum(isinstance(r, dict) and r.get('role') == category for r in result['rows'])
                    if count:
                        row['Quality total'] = count
                _metrics(row, summary[category], {'median_decode_tps': 'Decode (tok/s)', 'median_wall_s': 'Wall (s)',
                                                  'passed': 'Quality passed', 'pairs': 'Compared pairs',
                                                  'disagree': 'Disagreeing pairs'})
                _metrics(row, result, {'gpu_free_min_mib': 'Minimum free VRAM (MiB)'})
                rows.append(row)
        return rows

    if type(decision.get('order_signal')) is bool:
        verdict = 'Order signal' if decision['order_signal'] else 'No order signal'
        split = decision.get('split')
        if isinstance(split, dict):
            verdict = 'Traced diagnostic'
            for comparison in ('late', 'original', 'reordered'):
                pair = split.get(comparison)
                if not isinstance(pair, dict):
                    continue
                row = _base('Trace divergence', comparison.title(), verdict)
                for key in ('draft', 'verifier'):
                    if key not in pair:
                        continue
                    point = pair[key]
                    if point is None:
                        row[key.title() + ' split'] = 'Match through R6'
                    elif isinstance(point, dict) and all(type(point.get(k)) is int and 1 <= point[k] <= 999
                                                        for k in ('round', 'slot')):
                        row[key.title() + ' split'] = f"R{point['round']} / slot {point['slot']}"
                rows.append(row)
        results = {}
        for entry in journal:
            arm, batch = entry.get('arm'), entry.get('batch')
            if entry.get('event') != 'batch' or arm not in ('A1', 'B', 'A2') or type(batch) is not int or not 1 <= batch <= 6 or not isinstance(entry.get('summary'), dict):
                continue
            row = _base('Batch-order repeatability', arm, verdict)
            row['Batch'] = batch
            if arm not in results:
                results[arm] = _optional(fd, 'comparison/' + arm + '/result.json')
            _metrics(row, results[arm], {'gpu_free_min_mib': 'Minimum free VRAM (MiB)'})
            rows.append(_metrics(row, entry['summary'], _WORKFLOW))
        for arm, result in results.items():
            if not result or not isinstance(result.get('probes'), list):
                continue
            for probe in result['probes']:
                if not isinstance(probe, dict) or probe.get('batch') not in (2, 6):
                    continue
                row = _base('Retry probe', arm, verdict)
                row['Batch'] = probe['batch']
                _metrics(row, result, {'gpu_free_min_mib': 'Minimum free VRAM (MiB)'})
                rows.append(_metrics(row, probe, {'tps': 'Decode (tok/s)', 'wall_s': 'Wall (s)'}))
        return rows
    return []


def read_epoch(root: Path) -> list[dict]:
    """Return only curated scalar aggregates from a finalized epoch root."""
    root = Path(root)
    if not re.fullmatch(r'epoch\d+-(?:qual-)?[A-Za-z0-9_-]+', root.name):
        return []
    try:
        fd = _open_dir(root)
        try:
            return _read_epoch(fd, _journal(fd), _optional(fd, 'decision.json'))
        finally:
            os.close(fd)
    except (OSError, EvidenceError, ValueError, TypeError, OverflowError, RecursionError):
        return []

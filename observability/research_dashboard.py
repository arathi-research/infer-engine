"""Provision the offline Astra research view from curated aggregate rows."""

import csv
from io import StringIO
from hashlib import sha256


_DATASOURCE_TYPE = 'grafana-testdata-datasource'
_DATASOURCE_UID = 'strata-research-csv'
_SCOPE = 'Research comparison'
_CATEGORY = 'Recorded arm'

# Order the everyday comparison columns first; keep additional evidence available
# by scrolling right. Do not copy unrecognized columns into the provisioned JSON.
_IDENTITIES = ('Epoch', 'Experiment', 'Preset', 'Arm', 'Decision', 'Comparison', 'Run')
_DECODE = 'Decode (tok/s)'
_AGGREGATE_DECODE = 'Aggregate decode (tok/s)'
_CONTINUATION_DECODE = '256K continuation decode (tok/s)'
_CORE_METRICS = (
    _DECODE, _AGGREGATE_DECODE, _CONTINUATION_DECODE, 'TTFT (s)', 'Wall (s)',
    'Quality passed', 'Quality total', 'Minimum free VRAM (MiB)',
)
_CAMPAIGN_METRICS = (
    'Code decode (tok/s)', 'Cold 128K TTFT (s)', 'Cached TTFT (s)',
    '240K continuation wall (s)', 'Holdouts solved', 'Sustained count',
    '4K prefill (tok/s)', '4K prefill TTFT (s)',
)
_DETAIL_COLUMNS = (
    'Recovery', 'Integrity', 'Status', 'Round', 'Batch', 'Policy', 'Quality correct', 'Draft split', 'Verifier split',
    *_CAMPAIGN_METRICS,
    'First-pass solved', 'Verified repairs per hour', 'Retries', 'Checks (s)',
    'Reviewer (s)', 'Retry (s)', 'Cold seed wall (s)', 'Compared pairs', 'Disagreeing pairs', 'Adapter (ms)',
    *(f'{name} samples' for name in (
        _DECODE, _AGGREGATE_DECODE, _CONTINUATION_DECODE, 'TTFT (s)', 'Quality passed', 'Quality total',
        *_CAMPAIGN_METRICS,
    )),
)
_WIDTH = {
    'Epoch': 74, 'Experiment': 227, 'Preset': 154, 'Arm': 112, 'Decision': 187,
    'Comparison': 113, 'Run': 123, 'Minimum free VRAM (MiB)': 201, 'Policy': 170,
    'Recovery': 130, 'Integrity': 161,
}
_DECISION_COLORS = {
    'Recorded pass': 'green', 'Recorded fail': 'red', 'Blocked': 'orange',
    'Incomplete': 'orange', 'Failed recovery': 'red', 'Invalid recorded decision': 'red',
    'Unverified decision': 'yellow',
    'Traced diagnostic': 'blue', 'Diagnostic': 'blue', 'Reference': 'blue',
    'Order signal': 'blue', 'No order signal': 'blue', 'Stabilization signal': 'blue',
    'No stabilization signal': 'blue',
}
# Keep decode, latency, counts and memory on separate scales. Segment-specific
# series stay separate, even where they share units with another measurement.
_CHARTS = (
    ('Decode throughput', ' tok/s', (
        _DECODE, 'Code decode (tok/s)', _AGGREGATE_DECODE, _CONTINUATION_DECODE,
    ), 'Parallel aggregate decode, continuation, and short-code decode are different workloads; '
       'their throughputs are not interchangeable.'),
    ('Time to first token', ' s', (
        'TTFT (s)', 'Cold 128K TTFT (s)', 'Cached TTFT (s)', '4K prefill TTFT (s)',
    ), 'Cold, cached, and shorter prefills are distinct measurements.'),
    ('Quality checks', '', ('Quality passed', 'Quality total', 'First-pass solved', 'Holdouts solved'),
     'Counts, not percentages or rankings. Check the denominator and workload before comparing.'),
    ('Minimum free VRAM', ' MiB', ('Minimum free VRAM (MiB)',),
     'The lowest free VRAM reported by each observation, not allocated VRAM.'),
    ('Wall duration', ' s', ('Wall (s)', '240K continuation wall (s)', 'Cold seed wall (s)'),
     'Wall durations refer to the workload or segment named in the evidence.'),
)


def datasource() -> dict:
    """Return a standalone Grafana file-provisioning document."""
    return {
        'apiVersion': 1,
        'datasources': [{
            'name': 'Astra research evidence (CSV)', 'type': _DATASOURCE_TYPE,
            'uid': _DATASOURCE_UID, 'access': 'proxy', 'isDefault': False, 'editable': False,
        }],
    }


def _reference():
    return {'type': _DATASOURCE_TYPE, 'uid': _DATASOURCE_UID}


def _grid(x, y, w, h):
    return {'x': x, 'y': y, 'w': w, 'h': h}


def _text(panel_id, title, content, height):
    return {
        'id': panel_id, 'type': 'text', 'title': title, 'gridPos': _grid(0, 0, 24, height),
        'options': {'mode': 'markdown', 'content': content},
    }


def _target(columns, records):
    buffer = StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(records)
    return {
        'datasource': _reference(),
        'targets': [{'refId': 'A', 'datasource': _reference(), 'scenarioId': 'csv_content',
                     'csvContent': buffer.getvalue()}],
    }


def _measurement_labels(row):
    # The legacy adapter records these throughput measurements under the common
    # field. Rename only the fields whose meaning is specified by its presets.
    if _DECODE not in row:
        return row
    preset = (row.get('Preset') or '').lower()
    if preset in ('2x128k', '4x128k', '4x64k'):
        label = _AGGREGATE_DECODE
    elif preset == '256k':
        label = _CONTINUATION_DECODE
    else:
        return row
    row = row.copy()
    row[label] = row.pop(_DECODE)
    if f'{_DECODE} samples' in row:
        row[f'{label} samples'] = row.pop(f'{_DECODE} samples')
    return row


def _value(row, column):
    value = row.get(column)
    if column == 'Run' and value is not None:
        # TestData infers CSV column types; preserve leading zeroes in all-digit IDs.
        return f'#{value}'
    if type(value) is bool:
        # TestData only detects booleans when the first row is non-null.
        return 'Yes' if value else 'No'
    return value


def _table(rows):
    columns = [column for column in (*_IDENTITIES, *_CORE_METRICS, *_DETAIL_COLUMNS)
               if any(row.get(column) is not None for row in rows)]
    overrides = []
    for column in columns:
        width = _WIDTH.get(column, max(110, len(column) * 8 + 36))
        properties = [{'id': 'custom.width', 'value': width}]
        if column in ('Decision', 'Status'):
            properties.extend([
                {'id': 'custom.cellOptions', 'value': {'type': 'color-text'}},
                {'id': 'mappings', 'value': [{'type': 'value', 'options': {
                    status: {'text': status, 'color': color} for status, color in _DECISION_COLORS.items()
                }}]},
            ])
        overrides.append({'matcher': {'id': 'byName', 'options': column}, 'properties': properties})
    return {
        'id': 2, 'type': 'table', 'title': 'All experiment evidence',
        'description': 'Filter or sort any column. Comparison numbers are local to an experiment and run; '
                       'a blank epoch is pre-epoch evidence. A dash means not recorded, never zero.',
        'gridPos': _grid(0, 33, 24, 16),
        'options': {'showHeader': True, 'enablePagination': True, 'frozenColumns': {'left': 2}},
        'fieldConfig': {'defaults': {'noValue': '—', 'custom': {'filterable': True}}, 'overrides': overrides},
        **_target(columns, ([_value(row, column) for column in columns] for row in rows)),
    }


def _scope(row):
    epoch = 'Pre-epoch' if row.get('Epoch') is None else f"E{row['Epoch']}"
    experiment = row.get('Experiment') or 'Experiment not recorded'
    parts = [epoch, experiment]
    if row.get('Run') is not None:
        parts.append(f"#{row['Run']}")
    if row.get('Round') is not None:
        parts.append(f"R{row['Round']}")
    if row.get('Comparison') is not None:
        parts.append(f"C{row['Comparison']}")
    name = ' · '.join(parts)
    return name, 's' + sha256(name.encode()).hexdigest()[:16]


def _selector(scopes, initial):
    def escape(text):
        return text.replace(',', r'\,')

    return {
        'name': 'comparison_scope', 'label': 'Chart comparisons', 'type': 'custom',
        'multi': True, 'includeAll': False,
        'query': ','.join(f'{escape(text)} : {key}' for key, text in scopes.items()),
        'current': {'selected': True, 'text': [scopes[initial]], 'value': [initial]},
    }


def _category(row):
    experiment = row.get('Experiment') or 'Campaign'
    if row.get('Epoch') is not None:
        label = f"E{row['Epoch']}"
        if row.get('Policy'):
            label += ' ' + row['Policy']
        elif experiment.startswith(('Replay ', 'Retry probe', 'Split QSA', 'Request-local')):
            label += ' ' + experiment
    elif experiment.startswith(('V1a ', 'V1b ', 'R1 ', 'R2 ')):
        label = experiment.split()[0] + ' ' + row['Preset']
    elif experiment == 'Archived tuning':
        label = f"C{row['Comparison']} {row.get('Preset', '')}"
    else:
        label = experiment
        if row.get('Run'):
            label += ' #' + row['Run'][:4]
    return f"{row.get('Arm', '—')} · {label}"


def _chart(panel_id, index, title, unit, metrics, note, observations):
    return {
        'id': panel_id, 'type': 'barchart', 'title': title,
        'description': f'{note} Only recorded values for the selected chart comparisons are shown.',
        'gridPos': _grid(12 * (index % 2), 3 + 10 * (index // 2), 12, 10),
        'options': {
            'orientation': 'vertical', 'xField': _CATEGORY, 'xTickLabelRotation': -32,
            'xTickLabelMaxLength': 22, 'barRadius': 0.05, 'showValue': 'auto', 'stacking': 'none',
            'legend': {'showLegend': True, 'displayMode': 'list', 'placement': 'bottom'},
            'tooltip': {'mode': 'multi', 'sort': 'none', 'hideZeros': False},
        },
        'fieldConfig': {'defaults': {'unit': f'suffix:{unit}' if unit else 'none', 'min': 0,
                                     'color': {'mode': 'palette-classic'}}, 'overrides': []},
        'transformations': [
            {'id': 'filterByValue', 'options': {'type': 'include', 'match': 'all', 'filters': [{
                'fieldName': _SCOPE, 'config': {'id': 'regex', 'options': {'value': '^${comparison_scope:regex}$'}},
            }]}},
            {'id': 'filterFieldsByName', 'options': {'exclude': {'names': [_SCOPE]}}},
        ],
        **_target((_CATEGORY, _SCOPE, 'Experiment', 'Decision', *metrics), (
            [_category(row), key, row.get('Experiment'), row.get('Decision'), *(row.get(metric) for metric in metrics)]
            for key, row in observations if any(row.get(metric) is not None for metric in metrics)
        )),
    }


def dashboard(rows: list[dict]) -> dict:
    """Render a classic Grafana 12.4 dashboard from sanitized research rows."""
    result = {
        'uid': 'strata-research', 'title': 'Astra · Experiment Research', 'schemaVersion': 42,
        'description': 'Historical Astra comparisons from finalized, curated experiment evidence.',
        'tags': ['Astra', 'research', 'history'], 'editable': False, 'refresh': '',
        'timepicker': {'hidden': True}, 'templating': {'list': []},
    }
    if not rows:
        result['panels'] = [_text(1, 'No experiment evidence available',
                                 'Completed experiment evidence will appear here after it is indexed and provisioned. '
                                 'This dashboard does not display live telemetry.', 4)]
        return result

    rows = sorted((_measurement_labels(row) for row in rows),
                  key=lambda row: row.get('Epoch') or 0, reverse=True)
    observations = []
    scopes = {}
    coverage = {}
    available = set()
    chart_groups = [set(metrics) for _, _, metrics, _ in _CHARTS]
    chart_metrics = set().union(*chart_groups)
    for row in rows:
        observed = {metric for metric in chart_metrics if row.get(metric) is not None}
        if observed:
            text, key = _scope(row)
            scopes[key] = text
            coverage.setdefault(key, set()).update(observed)
            available.update(observed)
            observations.append((key, row))
    guidance = ('Select comparisons above. The filterable table below includes all runs.'
                if scopes else 'No chart measurements are recorded.')
    intro = _text(1, 'Historical experiment evidence',
                  f'**{len(rows)} observations.** {guidance} Compare like workloads only. '
                  'Missing measurements are not zeros.', 3)
    panels = [intro]
    if scopes:
        # Open on a comparison with broad measurement coverage, not the fastest arm.
        initial = max(scopes, key=lambda key: (sum(bool(group & coverage[key]) for group in chart_groups),
                                              len(coverage[key])))
        result['templating']['list'].append(_selector(scopes, initial))
        for panel_id, (title, unit, metrics, note) in enumerate(_CHARTS, 10):
            present = [metric for metric in metrics if metric in available]
            if present:
                panels.append(_chart(panel_id, len(panels) - 1, title, unit, present, note, observations))
        # Keep the verdict and recovery visible beside the measured values.
        fields = (_CATEGORY, 'Decision', 'Recovery', 'Integrity')
        panels.append({
            'id': 20, 'type': 'table', 'title': 'Selected arms · evidence status',
            'gridPos': _grid(12, 23, 12, 10), 'options': {'showHeader': True},
            'fieldConfig': {'defaults': {'noValue': '—'}, 'overrides': []},
            'transformations': panels[1]['transformations'],
            **_target((_SCOPE, *fields), ([key, _category(row), *(row.get(f) for f in fields[1:])]
                                          for key, row in observations)),
        })
    panels.append(_table(rows))
    result['panels'] = panels
    return result

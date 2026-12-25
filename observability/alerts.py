"""Local Grafana-managed alerts and their operator-facing alert centre."""

DATASOURCE = 'strata-local-prometheus'
FOLDER = 'Strata'
GROUP = 'strata-local'

# A complete five-minute picker history prevents a fresh exporter, handoff, or
# newly selected worker from inheriting the previous generation's measurements.
PICKER = '{job="sealed-picker"}'
NATIVE = '{job="strata"}'
WARM = (
    '(min_over_time(picker_expected_local{job="sealed-picker"}[5m]) == 1) '
    'and (max_over_time(picker_handoff{job="sealed-picker"}[5m]) == 0) '
    'and (count_over_time(picker_expected_local{job="sealed-picker"}[5m]) >= 18) '
    'and (count_over_time(picker_handoff{job="sealed-picker"}[5m]) >= 18) '
    'and (picker_generation_changed_seconds{job="sealed-picker"} >= 300) '
    'and (up{job="sealed-picker"} == 1)'
)
NATIVE_WARM = (
    f'({WARM}) and (min_over_time(picker_expected_native{PICKER}[5m]) == 1) '
    f'and (count_over_time(picker_expected_native{PICKER}[5m]) >= 18)'
)


def _gate(expr, warm=NATIVE_WARM):
    # Collapse the picker's scrape labels before matching the single local worker.
    return f'({expr}) and on() (max({warm}) == 1)'


def _performance(expr, *metrics):
    samples = ''.join(
        f' and on() (sum(count_over_time({metric}{{job=\"strata\"}}[10m])) >= 18)'
        for metric in metrics
    )
    return _gate(f'clamp_min(({expr}), 1){samples}') + f' and on() (max(picker_generation_changed_seconds{PICKER}) >= 600)'


def _drop(numerator, denominator, minimum, fraction):
    """Compare disjoint windows only within a single warmed generation."""
    def total(metric, window):
        return f'sum(increase({metric}{NATIVE}{window}))'

    now, before = '[10m]', '[30m] offset 10m'
    current, baseline = total(denominator, now), total(denominator, before)
    return _performance(
        f'({total(numerator, now)} / {current} < {fraction} * {total(numerator, before)} / {baseline}) '
        f'and ({current} >= {minimum}) and ({baseline} >= {3 * minimum}) '
        f'and on() (max(picker_generation_changed_seconds{PICKER}) >= 2400)',
        numerator, denominator)


RULES = [
    ('exporter-down', 'Picker exporter unavailable',
     '(min(up{job="sealed-picker"}) or vector(0)) == bool 0', '5m',
     'The sealed-picker exporter is down or its target is absent. Check its service and Prometheus scrape configuration. This alert is independent of picker telemetry.'),
    ('worker-down', 'Local worker endpoint unavailable',
     _gate('(min(picker_slots_up{job="sealed-picker"}) or vector(0)) == bool 0', WARM), '2m',
     'The selected local worker slots endpoint is unreachable. Check the worker service and local endpoint; intentional handoffs and startup are gated.'),
    ('native-down', 'Native metrics endpoint unavailable',
     _gate('(min(up{job="strata"}) or vector(0)) == bool 0'), '2m',
     'Native metrics are expected but the worker scrape is down or absent. Check the worker, relay, and Prometheus target.'),
    ('low-vram', 'Low free GPU memory',
     _gate('clamp_min((min(picker_gpu_free{job="sealed-picker"}) < 1073741824), 1)', WARM), '5m',
     'GPU free memory is below 1 GiB for 5 minutes. Inspect GPU allocations and reduce context or concurrency; a loaded model can legitimately reserve most VRAM.'),
    ('slow-decode', 'Sustained low decode throughput',
     _performance('(sum(increase(vllm:generation_tokens_total{job="strata"}[10m])) / sum(increase(strata:totals_decode_seconds_total{job="strata"}[10m])) < 15) and (sum(increase(strata:totals_decode_seconds_total{job="strata"}[10m])) >= 20) and (sum(increase(vllm:generation_tokens_total{job="strata"}[10m])) >= 100)', 'vllm:generation_tokens_total', 'strata:totals_decode_seconds_total'), '5m',
     'Decode is below 15 tokens/s over 10 minutes with at least 20 decode-seconds and 100 tokens. Inspect context length, GPU utilization and contention; workloads differ.'),
    ('decode-drop', 'Decode throughput dropped',
     _drop('vllm:generation_tokens_total', 'strata:totals_decode_seconds_total', 20, 0.65), '5m',
     'Decode tokens per active second fell over 35% vs the preceding 30 minutes on the same worker. Compare workload mix and GPU contention.'),
    ('cache-drop', 'Prefix cache reuse dropped',
     _drop('vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total', 1000, 0.65), '5m',
     'Cache reuse in the latest 10 minutes fell over 35% relative to the preceding 30 minutes on the same worker. Check context churn.'),
    ('high-ttft', 'High time to first token',
     _performance('(histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{job="strata"}[10m]))) > 30) and on() (sum(increase(vllm:time_to_first_token_seconds_count{job="strata"}[10m])) >= 10)', 'vllm:time_to_first_token_seconds_count'), '5m',
     'TTFT p95 exceeds 30 seconds with at least 10 observations in 10 minutes. Check long prefills, backlog, and cache reuse.'),
    ('queue-wait', 'Estimated queue wait is high',
     _performance('(avg_over_time(vllm:num_requests_waiting{job="strata"}[10m]) / on() sum(rate(vllm:request_success_total{job="strata"}[10m])) > 30) and on() (sum(increase(vllm:request_success_total{job="strata"}[10m])) >= 5) and on() (avg_over_time(vllm:num_requests_waiting{job="strata"}[10m]) >= 1) and on() (count_over_time(vllm:num_requests_waiting{job="strata"}[10m]) >= 35) and on() (min_over_time(vllm:num_requests_waiting{job="strata"}[5m]) >= 1) and on() (count_over_time(vllm:num_requests_waiting{job="strata"}[5m]) >= 18)', 'vllm:request_success_total', 'vllm:num_requests_waiting'), '5m',
     'Approximation: sampled average waiting requests divided by completed requests/second exceeds 30 seconds, with at least 5 completions and a continuous backlog of 1 over 5 minutes. This is not a measured per-request wait; inspect saturation and arrivals.'),
    ('queue-stalled', 'Queue backlog without completions',
     _gate('(min_over_time(vllm:num_requests_waiting{job="strata"}[5m]) >= 1) and (count_over_time(vllm:num_requests_waiting{job="strata"}[5m]) >= 18) and on() (sum(increase(vllm:request_success_total{job="strata"}[5m])) == 0) and on() (sum(count_over_time(vllm:request_success_total{job="strata"}[5m])) >= 18)'), '5m',
     'The queue has stayed nonempty for 5 minutes with no completed requests; check for a stalled worker or a very long running request.'),
    ('cache-regression', 'Low prefix cache reuse',
     _performance('(sum(increase(vllm:prefix_cache_hits_total{job="strata"}[10m])) / sum(increase(vllm:prefix_cache_queries_total{job="strata"}[10m])) < 0.25) and (sum(increase(vllm:prefix_cache_queries_total{job="strata"}[10m])) >= 1000)', 'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total'), '10m',
     'Prefix cache hit fraction is below 25% with at least 1000 queried tokens in 10 minutes. Check prompt reuse and cache pressure; unique prompts can naturally miss.'),
]


def provisioning():
    """Return Grafana OSS file-provisioning format, not the HTTP API format."""
    rules = []
    for uid, title, expr, duration, description in RULES:
        rules.append({
            'uid': 'strata-' + uid, 'title': title, 'condition': 'B',
            'data': [
                {'refId': 'A', 'queryType': '', 'relativeTimeRange': {'from': 600, 'to': 0},
                 'datasourceUid': DATASOURCE,
                 'model': {'refId': 'A', 'expr': expr, 'instant': True, 'range': False,
                           'intervalMs': 1000, 'maxDataPoints': 43200}},
                {'refId': 'B', 'queryType': '', 'relativeTimeRange': {'from': 0, 'to': 0},
                 'datasourceUid': '__expr__',
                 'model': {'refId': 'B', 'type': 'math', 'expression': '$A > 0',
                           'datasource': {'type': '__expr__', 'uid': '__expr__'},
                           'intervalMs': 1000, 'maxDataPoints': 43200}},
            ],
            'noDataState': 'OK', 'execErrState': 'Error', 'for': duration,
            'annotations': {'summary': title, 'description': description},
            'labels': {'scope': 'local'}, 'isPaused': False,
        })
    return {'apiVersion': 1, 'groups': [{'orgId': 1, 'name': GROUP, 'folder': FOLDER,
                                         'interval': '1m', 'rules': rules}]}


def install(native):
    from research import publish
    folder = native / 'grafana-provisioning/alerting'
    folder.mkdir(mode=0o700, exist_ok=True)
    publish(folder / 'strata.yml', provisioning())
    publish(native / 'dashboards/alerts.json', dashboard())


def dashboard():
    """Show actual Grafana-managed rule states, with thresholds and caveats."""
    notes = '\n'.join(f'- **{title}** ({duration}): {description}'
                      for _, title, _, duration, description in RULES)
    return {
        'uid': 'strata-alerts', 'title': 'Strata local alerts', 'schemaVersion': 39,
        'tags': ['strata', 'alerts'], 'timezone': 'browser', 'refresh': '1m',
        'time': {'from': 'now-1h', 'to': 'now'},
        'panels': [
            {'id': 1, 'title': 'Managed alert rule status', 'type': 'alertlist',
             'gridPos': {'x': 0, 'y': 0, 'w': 24, 'h': 12},
             'options': {'alertInstanceLabelFilter': '', 'alertName': '', 'dashboardAlerts': False,
                         'folderId': None, 'groupBy': [], 'groupMode': 'default', 'maxItems': 100,
                         'showInstances': True, 'sortOrder': 1, 'stateFilter': {'error': True,
                         'firing': True, 'inactive': True, 'noData': True, 'normal': True, 'pending': True},
                         'viewMode': 'list'}},
            {'id': 2, 'title': 'Thresholds and response', 'type': 'text',
             'gridPos': {'x': 0, 'y': 12, 'w': 24, 'h': 20},
             'options': {'mode': 'markdown', 'content':
                 'These are local heuristics for a Qwen4-class model on a 3090, not SLOs. '
                 'Empty performance series mean insufficient samples, idle or unavailable telemetry, not health. '
                 'Worker-dependent alerts wait for five minutes of stable picker state after startup or a switch; '
                 '10-minute performance windows also require ten minutes since the last switch. '
                 'Exporter failure is checked independently. No external notification destination is configured here.\n\n' + notes}},
        ],
    }


if __name__ == '__main__':
    from research import NATIVE
    install(NATIVE)

"""Provision and preflight the private Strata Prometheus/Grafana instance."""

import argparse
import http.client
import json
import os
import re
import stat
import sys
from pathlib import Path


COUNTERS = frozenset({
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:request_success_total",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total",
    "strata:totals_prompt_seconds_total", "strata:totals_decode_seconds_total",
})
GAUGES = frozenset({
    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
    "strata:live_state", "strata:live_tok_s", "strata:live_prefill_tok_s_mean",
})
HISTOGRAMS = frozenset({
    "vllm:time_to_first_token_seconds", "vllm:inter_token_latency_seconds",
    "vllm:e2e_request_latency_seconds",
})
OPTIONAL = frozenset({
    "strata:live_slots", "strata:last_hit_rate", "strata:gpu_util", "strata:gpu_mem_used_bytes",
    "strata:gpu_mem_total_bytes", "strata:ram_used_bytes", "strata:ram_total_bytes",
    "strata:gpu_temp_celsius", "strata:gpu_power_watts", "strata:cpu", "strata:live_prompt_read",
    "strata:engine_max_context", "strata:last_decode_tok_s",
})
CORE_SAMPLES = GAUGES | COUNTERS | {h + s for h in HISTOGRAMS for s in ("_bucket", "_sum", "_count")}
DASHBOARD_SAMPLES = CORE_SAMPLES | OPTIONAL | {"vllm:num_preemptions_total"}
METRIC = re.compile(r"\b(?:vllm|strata):[a-zA-Z0-9_:]+")
TYPE = re.compile(r"# TYPE ([a-zA-Z0-9_:]+) (counter|gauge|histogram)")
SAMPLE = re.compile(
    r'([a-zA-Z0-9_:]+)(?:\{((?:[^"}]|"(?:[^"\\]|\\.)*")*)\})?[ \t]+'
    r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?(?:[ \t]+-?[0-9]+)?[ \t]*'
)
STATE_LABEL = re.compile(r'(?:^|,)\s*state="(idle|unloaded|reading|generating)"\s*(?:,|$)')
INF_LABEL = re.compile(r'(?:^|,)\s*le="\+Inf"\s*(?:,|$)')
BODY_LIMIT_KB = 256
BODY_LIMIT = BODY_LIMIT_KB * 1024
DATASOURCE = "strata-local-prometheus"
PROM_USER = "strata-metrics"
UP = 'up{job="strata"}'
ENGINE = 'strata:live_state{job="strata"}'


class SetupError(Exception):
    """An operator-safe error; never include input contents or raw exceptions."""


def secret(path, pattern):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise SetupError("Credential files must be regular files owned by you and private (0600 or stricter).")
            value = f.read(4097).decode("ascii").removesuffix("\n")
    except (OSError, UnicodeError, ValueError):
        raise SetupError("Could not read a protected credential file.") from None
    if not re.fullmatch(pattern, value):
        raise SetupError("A protected credential file has an invalid value or format.")
    return value


def inspect_metrics(body):
    """Check typed families and actual samples, returning only fixed family names."""
    try:
        lines = body.decode("utf-8").split("\n")
    except UnicodeError:
        raise SetupError("Unsupported metrics schema: invalid text encoding.") from None
    types, samples, infinite, states = {}, set(), set(), set()
    for line in lines:
        line = line.rstrip("\r")
        if typed := TYPE.fullmatch(line):
            name, kind = typed.groups()
            if name in types:
                raise SetupError("Unsupported metrics schema: duplicate family type.")
            types[name] = kind
        elif line and not line.startswith("#"):
            sample = SAMPLE.fullmatch(line)
            if not sample:
                raise SetupError("Unsupported metrics schema: malformed sample.")
            name, labels = sample.groups()
            if name not in DASHBOARD_SAMPLES:
                continue
            samples.add(name)
            if name.endswith("_bucket") and INF_LABEL.search(labels or ""):
                infinite.add(name)
            if name == "strata:live_state" and (state := STATE_LABEL.search(labels or "")):
                states.add(state[1])
    missing = {n for n in GAUGES if types.get(n) != "gauge" or n not in samples}
    missing.update(n for n in COUNTERS if types.get(n) != "counter" or n not in samples)
    missing.update(h for h in HISTOGRAMS if types.get(h) != "histogram" or h + "_bucket" not in infinite
                   or h + "_count" not in samples or h + "_sum" not in samples)
    if len(states) != 4:
        missing.add("strata:live_state")
    if missing:
        raise SetupError("Unsupported metrics schema: missing or incompatible " + ", ".join(sorted(missing)) + ".")
    return sorted(n for n in OPTIONAL if n not in samples or types.get(n) != "gauge")


def preflight(worker_port, token, timeout):
    conn = http.client.HTTPConnection("127.0.0.1", worker_port, timeout=timeout)
    try:
        conn.request("GET", "/metrics", headers={"Accept": "text/plain", "Authorization": "Bearer " + token})
        with conn.getresponse() as response:
            if response.status in (401, 403):
                raise SetupError("Worker metrics authorization failed.")
            if 300 <= response.status < 400:
                raise SetupError("Worker metrics redirect refused.")
            if response.status != 200:
                raise SetupError("Worker metrics unavailable: unexpected HTTP status.")
            content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "text/plain":
                raise SetupError("Unsupported metrics content type: expected Prometheus text/plain.")
            body = response.read(BODY_LIMIT + 1)
    except TimeoutError:
        raise SetupError("Worker metrics request timed out.") from None
    except (OSError, http.client.HTTPException):
        raise SetupError("Worker metrics unavailable: connection or HTTP failure.") from None
    finally:
        conn.close()
    if len(body) > BODY_LIMIT:
        raise SetupError("Worker metrics exceeded the response size limit.")
    return inspect_metrics(body)


def upstream_replace(template, old, new):
    if template.count(old) != 1:
        raise SetupError("Upstream scrape configuration changed; review the local adaptation before use.")
    return template.replace(old, new)


def prometheus_config(template, state, worker_port, *, via_exporter=False):
    target = '    static_configs:\n      - targets: ["127.0.0.1:8080"]\n'
    if (re.findall(r"(?m)^ *- job_name: (.+)$", template) != ["strata"]
            or not template.endswith(target)):
        raise SetupError("Upstream scrape configuration changed; review the local adaptation before use.")
    template = upstream_replace(template, '  - job_name: strata\n    metrics_path: /metrics\n    scrape_interval: 15s\n',
                                f"""  - job_name: strata
    metrics_path: {"/strata" if via_exporter else "/metrics"}
    scrape_interval: 15s
    scrape_timeout: 5s
    scrape_protocols: [PrometheusText0.0.4]
    follow_redirects: false
    body_size_limit: {BODY_LIMIT_KB}KB
    sample_limit: 512
""")
    credential = state / ("exporter.key" if via_exporter else "worker.key")
    template = upstream_replace(template, "credentials_file: /etc/prometheus/strata-api-key",
                                "credentials_file: " + json.dumps(str(credential)))
    if worker_port is None:
        targets = "    static_configs: []\n"
    else:
        targets = f'    static_configs:\n      - targets: ["127.0.0.1:{worker_port}"]\n'
    template = upstream_replace(template, target, targets)
    return template + fr"""    relabel_configs:
      - target_label: instance
        replacement: worker
    metric_relabel_configs:
      - source_labels: [__name__]
        regex: '{'|'.join(sorted(DASHBOARD_SAMPLES))}'
        action: keep
      - source_labels: [state]
        regex: '|idle|unloaded|reading|generating'
        action: keep
      - source_labels: [gpu]
        regex: '|[0-9]{{1,2}}'
        action: keep
      - source_labels: [le]
        regex: '|\+Inf|[0-9]{{1,4}}(\.[0-9]{{1,4}})?'
        action: keep
      - target_label: model_name
        replacement: strata-worker
      - regex: '__name__|job|instance|model_name|state|gpu|le'
        action: labelkeep
"""


def status_query():
    # Matching on scrape identity also works before any worker label is present.
    support = [f'group by (job, instance) ({n}{{job="strata"}})' for n in sorted(CORE_SAMPLES)]
    support.extend(f'group by (job, instance) ({ENGINE[:-1]},state="{s}"}})'
                   for s in ("idle", "unloaded", "reading", "generating"))
    required = " and on (job, instance) ".join([f"({UP} == 1)", *support])
    return f"({UP} == 0) or ({required}) or (({UP} == 1) * 2)"


def panel_stat(panel_id, title, datasource, x, expr, defaults, **options):
    return {
        "id": panel_id, "title": title, "type": "stat", "datasource": datasource,
        "gridPos": {"x": x, "y": 0, "h": 5, "w": 8},
        "targets": [{"refId": "A", "expr": expr, "instant": True, "range": False, **options}],
        "fieldConfig": {"defaults": defaults},
        "options": {"graphMode": "none", "textMode": "name" if options else "value"},
    }


def dashboard_config(dashboard):
    datasource = {"type": "prometheus", "uid": DATASOURCE}
    if dashboard.get("uid") != "strata-serving" or [item.get("name") for item in dashboard["__inputs"]] != ["DS_PROMETHEUS"]:
        raise SetupError("Upstream dashboard identity or datasource changed; review the local mapping before use.")
    del dashboard["__inputs"]
    references = set()

    def adapt(node):
        if isinstance(node, dict):
            if node.get("uid") == "${DS_PROMETHEUS}":
                node["uid"] = DATASOURCE
            for key, value in node.items():
                if key in ("expr", "query", "definition") and isinstance(value, str):
                    references.update(METRIC.findall(value))
                    if key == "expr" and " / " in value:
                        _, denominator = value.split(" / ", 1)
                        node[key] = f"({value}) and ({denominator} > 0)"
                else:
                    adapt(value)
        elif isinstance(node, list):
            for item in node:
                adapt(item)

    adapt(dashboard)
    if not references or not references <= DASHBOARD_SAMPLES:
        raise SetupError("Upstream dashboard references changed; review the metric allowlist before use.")
    panels = dashboard["panels"]
    next_id = max(p["id"] for p in panels) + 1
    for panel in panels:
        panel["gridPos"]["y"] += 5
    health = status_query()
    panels[:0] = [
        panel_stat(next_id, "Scrape / schema", datasource, 0, health, {
            "noValue": "No configured target",
            "mappings": [{"type": "value", "options": {
                "0": {"text": "Down", "color": "red", "index": 0},
                "1": {"text": "Up · supported schema", "color": "green", "index": 1},
                "2": {"text": "Up · unsupported schema", "color": "orange", "index": 2},
            }}],
        }),
        panel_stat(next_id + 1, "Current engine state", datasource, 8,
                   f'({ENGINE} == 1) and on (job, instance) (({health}) == 1)',
                   {"noValue": "State unavailable"}, legendFormat="{{state}}"),
        {"id": next_id + 2, "title": "Reading the panels", "type": "text",
         "gridPos": {"x": 16, "y": 0, "h": 5, "w": 8}, "options": {"mode": "markdown", "content":
         "**Idle** is a reported engine state, not a scrape failure. A blank chart can mean an unexported "
         "series (slots, GPU or last-request telemetry), insufficient samples, or no observations in the window. "
         "`strata-worker` is a fixed monitoring label, not a picker alias."}},
    ]
    y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in panels)
    extra = (
        ("GPU temperature", "strata:gpu_temp_celsius", "celsius"),
        ("GPU power", "strata:gpu_power_watts", "watt"),
        ("CPU busy", "strata:cpu", "percent"),
        ("Last completed decode", "strata:last_decode_tok_s", "suffix: tok/s"),
        ("Prompt tokens read", "strata:live_prompt_read", "short"),
        ("Maximum context", "strata:engine_max_context", "short"),
    )
    for i, (title, metric, unit) in enumerate(extra):
        panels.append({
            "id": next_id + 3 + i, "title": title, "type": "timeseries", "datasource": datasource,
            "gridPos": {"x": i % 2 * 12, "y": y + i // 2 * 8, "h": 8, "w": 12},
            "targets": [{"refId": "A", "expr": metric + '{job="strata",model_name=~"$model",instance=~"$instance"}'}],
            "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        })
    return dashboard


def private_write(path, text):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(text)


def provision(state, source, worker_port, token, prom_password, bcrypt, grafana_password, prom_port, grafana_port,
              enable_scrape, timeout):
    try:
        state = state.resolve()
    except (OSError, RuntimeError):
        raise SetupError("Could not resolve the private state directory.") from None
    # Grafana expands providers inside the ini value; these characters cannot be quoted safely in a $__file value.
    if re.search(r'[\r\n{}$";#]', str(state)):
        raise SetupError("Choose a state directory without Grafana configuration metacharacters.")
    if state.exists():
        raise SetupError("Choose a new private state directory; existing state was not changed.")
    if any((parent / ".git").exists() for parent in state.parents):
        raise SetupError("Choose a private state directory outside Git checkouts.")
    try:
        template = (source / "docs/monitoring/prometheus.yml").read_text(encoding="utf-8")
        upstream_dashboard = json.loads((source / "docs/monitoring/grafana-strata.json").read_text(encoding="utf-8"))
        scrape = prometheus_config(template, state, worker_port if enable_scrape else None)
        dashboard = dashboard_config(upstream_dashboard)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Could not load the expected Strata monitoring source assets.") from None
    missing = preflight(worker_port, token, timeout) if enable_scrape else None
    grafana_config = f"""[server]
http_addr = 127.0.0.1
http_port = {grafana_port}
root_url = http://127.0.0.1:{grafana_port}/

[paths]
data = "{state / 'grafana-data'}"
logs = "{state / 'grafana-data/log'}"
plugins = "{state / 'grafana-data/plugins'}"
provisioning = "{state / 'grafana-provisioning'}"

[security]
admin_password = $__file{{{state / 'grafana-admin.password'}}}
disable_gravatar = true

[auth.basic]
enabled = true

[auth.anonymous]
enabled = false

[users]
allow_sign_up = false

[analytics]
reporting_enabled = false
check_for_updates = false
check_for_plugin_updates = false

[plugins]
preinstall_disabled = true
"""
    ds = {"apiVersion": 1, "datasources": [{**dashboard["panels"][0]["datasource"], "name": "Strata Prometheus",
           "access": "proxy", "url": f"http://127.0.0.1:{prom_port}", "isDefault": True, "basicAuth": True,
           "basicAuthUser": PROM_USER, "secureJsonData": {"basicAuthPassword": prom_password},
           "jsonData": {"timeInterval": "15s"}, "editable": False}]}
    provider = {"apiVersion": 1, "providers": [{"name": "strata-serving", "type": "file",
                "allowUiUpdates": False, "options": {"path": str(state / "dashboards")}}]}
    try:
        state.mkdir(mode=0o700)
    except OSError:
        raise SetupError("Could not create a new private state directory.") from None
    try:
        for directory in ("dashboards", "grafana-data", "grafana-provisioning", "grafana-provisioning/datasources",
                          "grafana-provisioning/dashboards", "prometheus-data"):
            (state / directory).mkdir(mode=0o700)
        for filename, text in {
            "worker.key": token + "\n", "prometheus.yml": scrape,
            "prometheus-web.yml": json.dumps({"basic_auth_users": {PROM_USER: bcrypt}}) + "\n",
            "grafana-admin.password": grafana_password + "\n", "grafana.ini": grafana_config,
            "grafana-provisioning/datasources/strata.yml": json.dumps(ds) + "\n",
            "grafana-provisioning/dashboards/strata.yml": json.dumps(provider) + "\n",
            "dashboards/strata.json": json.dumps(dashboard, indent=2) + "\n",
        }.items():
            private_write(state / filename, text)
    except OSError:
        raise SetupError("Could not finish private provisioning; discard the incomplete state directory.") from None
    return missing


def port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return number


def seconds(value):
    number = float(value)
    if not 0 < number <= 30:
        raise argparse.ArgumentTypeError("timeout must be above 0 and at most 30 seconds")
    return number


def print_preflight(missing):
    print("Worker exports the expected Strata Prometheus families.")
    if missing:
        print("Optional families absent: " + ", ".join(missing) + ".")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight", help="make one authenticated GET to the explicitly selected loopback port")
    render = commands.add_parser("provision", help="render private local configs, with scraping disabled by default")
    for command in (check, render):
        command.add_argument("--worker-port", type=port, required=command is check)
        command.add_argument("--worker-key-file", type=Path, required=True)
        command.add_argument("--timeout", type=seconds, default=3)
    render.add_argument("--state-dir", type=Path, required=True)
    render.add_argument("--strata-source", type=Path, required=True)
    render.add_argument("--prometheus-password-file", type=Path, required=True)
    render.add_argument("--prometheus-bcrypt-file", type=Path, required=True)
    render.add_argument("--grafana-password-file", type=Path, required=True)
    render.add_argument("--prometheus-port", type=port, default=19090)
    render.add_argument("--grafana-port", type=port, default=13000)
    render.add_argument("--enable-scrape", action="store_true", help="preflight the worker before writing an active target")
    args = parser.parse_args(argv)
    try:
        token = secret(args.worker_key_file, r"[A-Za-z0-9._~+/-]+=*")
        if args.command == "preflight":
            print_preflight(preflight(args.worker_port, token, args.timeout))
        else:
            if args.enable_scrape != (args.worker_port is not None):
                raise SetupError("Use --enable-scrape and --worker-port together to select an active target.")
            if len({args.prometheus_port, args.grafana_port, args.worker_port}) != 3:
                raise SetupError("Worker, Prometheus and Grafana must use distinct ports.")
            missing = provision(
                args.state_dir, args.strata_source, args.worker_port, token,
                secret(args.prometheus_password_file, r"[0-9a-f]{48,128}"),
                secret(args.prometheus_bcrypt_file, r"\$2[aby]\$(?:1[0-4])\$[./A-Za-z0-9]{53}"),
                secret(args.grafana_password_file, r"[!-~]{12,128}"),
                args.prometheus_port, args.grafana_port, args.enable_scrape, args.timeout,
            )
            if missing is not None:
                print_preflight(missing)
            print("Local configuration written. Scraping is " + ("configured." if args.enable_scrape else "disabled."))
    except SetupError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

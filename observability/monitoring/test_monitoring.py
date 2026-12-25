import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from monitoring import setup


STRATA = Path(__file__).resolve().parents[3] / "Strata"
SOURCE = STRATA / "docs/monitoring"
KEY = "synthetic-bearer-canary"
MODEL = 'synthetic "model" canary'
CANARY = "synthetic-response-canary"


def exporter():
    # Load only the standalone renderer: never instantiate a live service or import the engine.
    spec = importlib.util.spec_from_file_location("upstream_exporter", STRATA / "terminal/serve/prometheus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(complete=False):
    upstream = exporter()
    record = {"engine": {"model": MODEL, "max_context": 1000}, "live": {"state": "idle"}}
    latencies = upstream.Latencies()
    if complete:
        record["live"]["slots"] = [{"state": "idle"}]
        record["live"]["prompt_read"] = 20
        record["totals"] = {"requests": 1, "prompt_tokens": 30, "reused": 15, "output_tokens": 3}
        record["requests"] = [{"hit_rate": 0.9, "decode_tok_s": 25}]
        record["hardware"] = {"ram_used": 1024, "ram_total": 2048, "cpu": 12,
                              "gpus": [{"index": 0, "util": 5, "mem_used": 100, "mem_total": 200,
                                        "temp": 35, "power": 45}]}
        latencies.observe(0.1, 3, 0.08, 0.2)
    return upstream.render(record, latencies.snapshot()).encode()


@contextlib.contextmanager
def mock_worker(body, *, content_type="text/plain; version=0.0.4; charset=utf-8", status=200, stall=False):
    requests = []
    received = threading.Event()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            authenticated = self.headers.get("Authorization") == "Bearer " + KEY
            requests.append((self.path, self.headers.get("Accept"), authenticated))
            received.set()
            if stall:
                release.wait(2)
                return
            if not authenticated:
                self.send_response(401)
            else:
                self.send_response(status)
            self.send_header("Content-Type", content_type)
            if status == 302:
                self.send_header("Location", "/not-the-scrape")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.block_on_close = True
        server.daemon_threads = False
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port, requests, received
        finally:
            release.set()
            server.shutdown()
            thread.join()


def invoke(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = setup.main(argv)
    return result, out.getvalue() + err.getvalue()


class PreflightTests(unittest.TestCase):
    def test_idle_compatible_even_when_optional_telemetry_is_absent(self):
        with mock_worker(fixture()) as (port, requests, _), patch.dict(os.environ, {
            "http_proxy": "http://127.0.0.1:0", "HTTP_PROXY": "http://127.0.0.1:0", "no_proxy": "", "NO_PROXY": "",
        }):
            missing = setup.preflight(port, KEY, 1)
        self.assertIn("strata:live_slots", missing)
        self.assertIn("strata:gpu_mem_used_bytes", missing)
        self.assertEqual(requests, [("/metrics", "text/plain", True)])

    def test_gates_bad_content_type_schema_authorization_and_redirect(self):
        cases = (
            (b'{"message":"' + CANARY.encode() + b'"}', {"content_type": "application/json"}, KEY, "content type"),
            (f"llamacpp:requests_processing{{model_name=\"{CANARY}\"}} 0\n".encode(), {}, KEY, "schema"),
            (b"", {}, "wrong-key", "authorization"),
            (b"", {"status": 302}, KEY, "redirect refused"),
            (b"x" * (setup.BODY_LIMIT + 1), {}, KEY, "size limit"),
        )
        for body, options, key, expected in cases:
            with self.subTest(expected=expected), mock_worker(body, **options) as (port, requests, _):
                with self.assertRaisesRegex(setup.SetupError, expected) as failure:
                    setup.preflight(port, key, 1)
                self.assertFalse(any(value in str(failure.exception) for value in (KEY, MODEL, CANARY)))
                self.assertEqual(len(requests), 1)

    def test_times_out_on_an_unresponsive_listener(self):
        with mock_worker(b"", stall=True) as (port, _, received):
            with self.assertRaisesRegex(setup.SetupError, "timed out"):
                setup.preflight(port, KEY, 0.15)
            self.assertTrue(received.is_set())

    def test_core_histogram_requires_bucket_sum_and_count(self):
        body = fixture(complete=True)
        for component in (b"_sum", b"_count", b"_bucket"):
            sample_name = b"vllm:time_to_first_token_seconds" + component
            missing = b"\n".join(line for line in body.split(b"\n") if not line.startswith(sample_name))
            with self.subTest(component=component), self.assertRaisesRegex(setup.SetupError, "time_to_first_token_seconds"):
                setup.inspect_metrics(missing)

    def test_credentials_must_be_private_regular_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "key"
            setup.private_write(path, KEY + "\n")
            path.chmod(0o644)
            with self.assertRaisesRegex(setup.SetupError, "private"):
                setup.secret(path, r"[-a-z]+")
            path.chmod(0o600)
            symlink = path.with_name("link")
            symlink.symlink_to(path)
            with self.assertRaisesRegex(setup.SetupError, "protected"):
                setup.secret(symlink, r"[-a-z]+")
            self.assertTrue(setup.secret(path, r"[-a-z]+") == KEY)


class ProvisioningTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = root / "private state"
        self.prom_password = "a0" * 24
        inputs = {"worker-key-file": KEY, "prometheus-password-file": self.prom_password,
                  "prometheus-bcrypt-file": "$2y$12$" + "a" * 53, "grafana-password-file": "synthetic-admin-canary"}
        self.argv = ["provision", "--state-dir", str(self.state), "--strata-source", str(STRATA)]
        for argument, value in inputs.items():
            path = root / argument
            setup.private_write(path, value + "\n")
            self.argv.extend(["--" + argument, str(path)])

    def test_disabled_config_maps_upstream_without_worker_traffic_or_secret_output(self):
        with patch.object(socket, "create_connection", side_effect=AssertionError("unexpected worker traffic")):
            status, text = invoke(self.argv)
        self.assertEqual(status, 0)
        self.assertIn("disabled", text)
        self.assertFalse(any(canary in text for canary in (KEY, MODEL, CANARY, self.prom_password, "synthetic-admin-canary")))
        self.assertEqual(self.state.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(path.stat().st_mode & 0o077 == 0 for path in self.state.rglob("*")))
        conf = (self.state / "prometheus.yml").read_text()
        self.assertNotIn("127.0.0.1:8080", conf)
        self.assertIn("static_configs: []", conf)
        self.assertIn("credentials_file:", conf)
        data = json.loads((self.state / "grafana-provisioning/datasources/strata.yml").read_text())["datasources"][0]
        self.assertTrue(data["basicAuth"] and data["access"] == "proxy" and data["url"] == "http://127.0.0.1:19090")
        dashboard = (self.state / "dashboards/strata.json").read_text()
        self.assertNotIn("${DS_PROMETHEUS}", dashboard)
        self.assertIn(data["uid"], dashboard)
        self.assertFalse(any(canary in dashboard for canary in (KEY, MODEL, CANARY, self.prom_password)))

    def test_refuses_to_persist_credentials_under_a_checkout(self):
        (self.state.parent / ".git").mkdir()
        status, text = invoke(self.argv)
        self.assertEqual(status, 1)
        self.assertIn("outside Git", text)
        self.assertFalse(self.state.exists())

    def test_active_target_is_written_only_after_successful_preflight(self):
        assets = [SOURCE / "prometheus.yml", SOURCE / "grafana-strata.json"]
        before = [hashlib.sha256(path.read_bytes()).digest() for path in assets]
        with mock_worker(CANARY.encode(), content_type="application/json") as (port, _, _):
            status, text = invoke([*self.argv, "--enable-scrape", "--worker-port", str(port)])
            self.assertEqual(status, 1)
            self.assertNotIn(CANARY, text)
            self.assertFalse(self.state.exists())
        with mock_worker(fixture(complete=True)) as (port, requests, _):
            status, text = invoke([*self.argv, "--enable-scrape", "--worker-port", str(port)])
            self.assertEqual(status, 0)
            self.assertEqual(requests, [("/metrics", "text/plain", True)])
            conf = (self.state / "prometheus.yml").read_text()
            self.assertIn(f'targets: ["127.0.0.1:{port}"]', conf)
            self.assertIn("scrape_protocols: [PrometheusText0.0.4]", conf)
            self.assertIn("replacement: strata-worker", conf)
            self.assertIn("action: labelkeep", conf)
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).digest() for path in assets])

    def test_provisioned_queries_match_the_upstream_exposition(self):
        dashboard = load_dashboard()
        emitted = {match[1] for line in fixture(complete=True).decode().splitlines() if (match := setup.SAMPLE.fullmatch(line))}
        names = {name for panel in dashboard["panels"] for target in panel.get("targets", [])
                 for name in setup.METRIC.findall(target["expr"])}
        self.assertEqual(names - emitted, set())
        for title, unit in {"Time to first token (p50 / p95)": "s", "Time between tokens (p50 / p95)": "s",
                            "Request duration (p50 / p95)": "s", "Tokens per second": "suffix: tok/s",
                            "Prompt tokens served from the cache": "percentunit", "MTP drafts accepted": "percentunit",
                            "GPU memory, per card": "bytes"}.items():
            panel = next(p for p in dashboard["panels"] if p["title"] == title)
            self.assertEqual(panel["fieldConfig"]["defaults"]["unit"], unit)
        self.assertEqual(setup.inspect_metrics(fixture(complete=True)), [])

    @unittest.skipUnless(shutil.which("promtool"), "promtool unavailable")
    def test_promtool_accepts_rendered_server_and_web_configuration(self):
        with mock_worker(fixture()) as (port, _, _):
            status, _ = invoke([*self.argv, "--enable-scrape", "--worker-port", str(port)])
        self.assertEqual(status, 0)
        run_promtool("check", "config", self.state / "prometheus.yml")
        run_promtool("check", "web-config", self.state / "prometheus-web.yml")


def load_dashboard():
    return setup.dashboard_config(json.loads((SOURCE / "grafana-strata.json").read_text()))


def run_promtool(*argv):
    result = subprocess.run(["promtool", *argv], capture_output=True, text=True, timeout=5)
    if result.returncode:
        # Inputs in these integration tests are synthetic and contain no operator credentials.
        raise AssertionError(result.stdout + result.stderr)


@unittest.skipUnless(shutil.which("promtool"), "promtool unavailable")
class PromQLTests(unittest.TestCase):
    def test_status_blank_ratios_and_counter_reset(self):
        panels = {p["title"]: p for p in load_dashboard()["panels"]}

        def query(title):
            return panels[title]["targets"][0]["expr"].replace("$model", ".*").replace("$instance", ".*")

        labels = '{job="strata",instance="worker"}'
        model_labels = '{job="strata",instance="worker",model_name="strata-worker"}'
        state_labels = model_labels[:-1] + ',state="idle"}'
        status = query("Scrape / schema")
        state = query("Current engine state")
        cache = query("Prompt tokens served from the cache")
        draft = query("MTP drafts accepted")
        healthy = [{"series": name + model_labels, "values": "0 0 0 0 0"}
                   for name in setup.CORE_SAMPLES - {"strata:live_state"}]
        healthy.extend({"series": "strata:live_state" + model_labels[:-1] + f',state="{s}"}}',
                        "values": "1 1 1 1 1" if s == "idle" else "0 0 0 0 0"}
                       for s in ("idle", "unloaded", "reading", "generating"))

        def sample(metric_labels, value):
            return {"labels": metric_labels, "value": value}

        def case(inputs, expect):
            return {"interval": "15s", "input_series": [{"series": n, "values": v} for n, v in inputs],
                    "promql_expr_test": [{"expr": expr, "eval_time": "1m", "exp_samples": samples}
                                         for expr, samples in expect]}

        cases = [
            case([], [(status, [])]),
            case([("up" + labels, "0 0 0 0 0")], [(status, [sample("up" + labels, 0)]), (state, [])]),
            case([("up" + labels, "1 1 1 1 1")], [(status, [sample(labels, 2)]), (state, [])]),
            case([("up" + labels, "1 1 1 1 1")], [(status, [sample("up" + labels, 1)]),
                                                  (state, [sample("strata:live_state" + state_labels, 1)])]),
            case([("vllm:prefix_cache_queries_total" + model_labels, "40 60 10 30 50"),
                  ("vllm:prefix_cache_hits_total" + model_labels, "20 30 5 15 25"),
                  ("vllm:spec_decode_num_draft_tokens_total" + model_labels, "0 0 0 0 0"),
                  ("vllm:spec_decode_num_accepted_tokens_total" + model_labels, "0 1 2 3 4")],
                 [(cache, [sample('{model_name="strata-worker"}', 0.5)]), (draft, [])]),
        ]
        cases[3]["input_series"].extend(healthy)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cases.yml"
            path.write_text(json.dumps({"evaluation_interval": "15s", "tests": cases}))
            run_promtool("test", "rules", path)


if __name__ == "__main__":
    unittest.main()

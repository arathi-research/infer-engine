# Private serving-health dashboard

This monitors the selected **Strata worker** without changing the inference path. Use existing local Prometheus 3.x and Grafana 12.x installations. Run these commands from `infer-server/observability`.

## Persistent installation

The installed `strata-observe.target` starts the four user services at boot
with user lingering enabled. It is independent of `picker-local.service`.
It neither selects a preset nor restarts a worker. The authenticated loopback
exporter checks the deployed router's shared handoff lease, selected generation
and connected peer before sending the worker key. Prometheus receives only the
exporter key. A switch may briefly show a down target. Non-Strata presets do
not export native Qwen4 metrics; the GPU dashboard stays available. Native
collection resumes on the next compatible selection (15 s scrapes, history
retries within 30 s). Old history and time series remain on disk.

```sh
# Before a GPU qualification, stop the entire target. Do not start it during a lease.
systemctl --user stop strata-observe.target
# After handback, ownership and idle checks:
systemctl --user start strata-observe.target
systemctl --user is-active 'strata-observe-*.service'
systemctl --user is-enabled strata-observe.target
# To permanently disable monitoring, including boot startup:
systemctl --user disable --now strata-observe.target
```

To update this host from `infer-server/observability`, first stop the target
and verify all four processes are stopped. Keep the existing private `native/`
Grafana provisioning and credentials, `sealed/` exporter key and TSDB,
and `runtime/` distributions. Both worker key files must match the installed
picker. The units use private copies so Git branch changes cannot change
running code. The user's separate `strata-observe/` directory holds SQLite
and on-demand HTML snapshots.

```sh
set -eu
umask 077
base="$HOME/.local/state/strata-observability"
install -d -m 700 "$base/service/monitoring"
mkdir -p "$HOME/.config/systemd/user"
install -m 600 observe.py campaigns.py astra_epochs.py historical.py research.py research_dashboard.py "$base/service/"
install -m 600 alerts.py traces.py trace_index.py trace_view.py "$base/service/"
install -d -m 700 "$HOME/.omp/agent/extensions"
install -m 600 strata-traces.js "$HOME/.omp/agent/extensions/"
install -m 600 monitoring/{picker,sealed,setup}.py "$base/service/monitoring/"
python3 -B -m monitoring.sealed persistent-config "$base/sealed" --strata-source ../../Strata > "$base/service/prometheus.yml.new"
"$base/runtime/promtool" check config "$base/service/prometheus.yml.new"
mv "$base/service/prometheus.yml.new" "$base/service/prometheus.yml"
install -m 644 systemd/strata-observe* "$HOME/.config/systemd/user/"
# Set RESEARCH_ROOT to the absolute path of the completed research directory.
: "${RESEARCH_ROOT:?Set RESEARCH_ROOT to the research directory}"
install -d -m 700 "$HOME/.config/strata-observability"
# systemd EnvironmentFile syntax: quote the path; do not include quotes or newlines in it.
printf "RESEARCH_ROOT='%s'\n" "$RESEARCH_ROOT" > "$HOME/.config/strata-observability/research.env"
chmod 600 "$HOME/.config/strata-observability/research.env"
systemctl --user daemon-reload
python3 -B "$base/service/research.py" --root "$RESEARCH_ROOT" --refresh
python3 -B "$base/service/alerts.py"
python3 -B "$base/service/trace_index.py" --refresh
systemctl --user enable strata-observe-research.timer strata-observe-traces.timer
systemctl --user enable --now strata-observe.target
```

The foreground examples below are for separate manual setups only. Do not
start them alongside the target or reuse its ports or data directories.

## OMP traces and alerts

Open `http://127.0.0.1:13000/d/omp-traces/omp-agent-traces` or
`http://127.0.0.1:13000/d/strata-alerts/strata-local-alerts` on the host.
Anyone with dashboard access can see the metadata. Reload an open tab for updated trace snapshots.

- Start a fresh OMP session with extensions enabled for tool duration and configured
  effort. The hook requires the default `~/.omp/agent/sessions/` layout. It uses
  asynchronous local delivery; no conversation, arguments, result bodies, error
  text, paths or credentials are exported. Abrupt exits may lose events.
- `strata-observe-traces.timer` imports the existing `~/.omp/stats.db` read-only
  and collects queued hook events about once a minute. It does not force an OMP
  stats sync or read transcript files. Historical coverage depends on the existing
  stats index. The index at `~/.local/state/strata-traces/traces.sqlite` retains
  30 days; open `~/.local/state/strata-traces/explorer.html` for a searchable
  snapshot including sessions beyond the bounded Grafana detail view. Grafana
  dashboard versions and saved copies are separate from SQLite retention.
- Tree numbers show parentage, not a call order guarantee. Usage counts are
  provider-reported; latency is in milliseconds. “Measured” counts tools with
  actual execution duration. Preset labels follow explicit router model aliases,
  not whichever worker is currently running. Speculation is worker-wide: the
  client completion and worker history do not share a request identifier.
- Managed rules appear under **Alerting → Alert rules → Strata**. They evaluate
  every minute while Grafana is up. This is local visibility, not an external
  notification service or a watchdog for Grafana itself. Thresholds, workload
  requirements and response guidance are on the alert dashboard. Sampled backlog
  divided by completion rate estimates queue wait; it is not an individual
  request timer. “Normal (Nodata)” is not an attestation of health.
- During qualification stop the target as above. This pauses Grafana evaluation
  and both timers, not writes by already-loaded OMP hooks. On return, monitoring
  waits for stable picker data before worker-dependent rules can fire. To turn
  tracing off separately, disable `strata-observe-traces.timer` with `--now`,
  remove the installed `strata-traces.js` extension and restart OMP. The trace
  index, pending envelopes and published snapshots are not automatically deleted.

Offline tests require Node 22+ for hook events and `promtool` for rule scenarios:
`python3 -B -m unittest test_traces test_trace_index test_alerts monitoring.test_picker`.

## Inference research

Open `http://127.0.0.1:13000/d/strata-research` on the host with the
existing Grafana login.
Research is a snapshot of recorded experiments, independent of the live time picker.
Use the comparison selector for charts, and filter the evidence table for other runs.
Compare only within a matching workload: parallel decode is aggregate, not per slot;
workflow wall time is not single-reply latency. Quality counts are local to the test
suite. A diagnostic signal is not a release verdict. Gaps are not zero.

`strata-observe-research.timer` runs once after monitoring starts and about every
two minutes thereafter. It pauses with the target. Each scan indexes new finalized
[receipts](../README.md#automatic-discovery) and replaces the provisioned dashboard
only on change. The bundled CSV datasource reads embedded, real aggregate rows;
there is no remote plugin, SQLite listener, new port, or prompt export. Users with
dashboard access can read those aggregate rows. Grafana polls provisioned files;
reload an already open tab for new comparisons. On first installation restart
**only Grafana** after provisioning its new datasource if it was already running.

```sh
systemctl --user list-timers strata-observe-research.timer
journalctl --user -u strata-observe-research.service -n 8
# Pause automated imports independently:
systemctl --user disable --now strata-observe-research.timer
```

## Grafana over Tailscale

On another authorized device, use the host's Tailscale address and TCP port
13000 to open `/d/strata-serving/strata-and-vllm`. Use the same Grafana login.
This is HTTP inside the encrypted Tailscale tunnel, not a public URL. On the host,
use `http://127.0.0.1:13000`. Prometheus, the exporter and the private history
database are not forwarded.

The optional `strata-observe-tailnet.socket` defaults to an owner-only Unix
socket in the user runtime directory, not a network listener. To opt in to
remote access, run `tailscale ip` on the host, then use
`systemctl --user edit strata-observe-tailnet.socket` to add this drop-in,
substituting the host's actual Tailscale addresses:
 
```ini
[Socket]
ListenStream=
BindToDevice=tailscale0
FreeBind=yes
ListenStream=<TAILSCALE_IPV4>:13000
# Optional: ListenStream=[<TAILSCALE_IPV6>]:13000
```
 
The empty `ListenStream=` removes the default Unix listener. Do not use wildcard
addresses. The forwarding service starts on demand and exits when idle. After
saving the drop-in, run `systemctl --user enable --now strata-observe-tailnet.socket`.
If the node is re-enrolled, update the drop-in with its new addresses and
restart the socket. To remove remote access without stopping local Grafana:

```sh
systemctl --user disable --now strata-observe-tailnet.socket
```

## Offline check

```sh
python3 -m unittest -v monitoring.test_monitoring
```

This uses an authenticated synthetic server on an ephemeral loopback port and the Strata checkout's standalone metrics renderer. It sends nothing to the picker or serving worker. If `promtool` is installed, it also checks the generated Prometheus configs and runs offline PromQL cases for scrape states, a counter reset and an empty denominator. A skip does not verify Prometheus or Grafana integration.

## Prepare a private dashboard without a worker target

Use an account and private directory outside the checkouts for state and secrets. Commands below assume the sibling `Strata` checkout, one local account for both observability processes, and a fresh state directory. Keep the provided worker bearer key in an existing owner-only file (`0600` or `0400`); do not paste it into a command, shell variable, browser, or repo. For an offline, no-target preview use a separately generated dummy worker key file.

```sh
umask 077
base="$HOME/.local/state/strata-observability"
mkdir -p -m 700 "$base"
secrets=$(mktemp -d "$base/credentials.XXXXXXXX")
state="$base/monitoring-offline"

python3 -c 'import secrets; print(secrets.token_hex(24))' > "$secrets/prometheus.password"
python3 -c 'import secrets; print(secrets.token_hex(24))' > "$secrets/grafana.password"
python3 -c 'import secrets; print(secrets.token_hex(24))' > "$secrets/offline-worker.key"
```

Provide a matching bcrypt hash for the Prometheus password file. For example, with an existing `htpasswd` binary (Apache utilities):

```sh
htpasswd -niBC 12 strata-metrics < "$secrets/prometheus.password" \
  | cut -d: -f2 > "$secrets/prometheus.bcrypt"

python3 -m monitoring.setup provision \
  --state-dir "$state" --strata-source ../../Strata \
  --worker-key-file "$secrets/offline-worker.key" \
  --prometheus-password-file "$secrets/prometheus.password" \
  --prometheus-bcrypt-file "$secrets/prometheus.bcrypt" \
  --grafana-password-file "$secrets/grafana.password"
```

Provisioning adapts Strata's scrape config and dashboard directly from source; there is no dashboard JSON fork. It binds Grafana to `127.0.0.1:13000` and maps every upstream `${DS_PROMETHEUS}` reference to the built-in proxy datasource `strata-local-prometheus`. Grafana reads Prometheus at `http://127.0.0.1:19090` using Basic credentials from a private datasource provisioning file. Prometheus reads its bcrypt verifier from a separate private web config. Grafana login is enabled; anonymous access and sign-up are disabled. The state directory and its subdirectories are `0700`; provisioning files are `0600`. Do not reuse the offline state for a live target.

Optional static checks, if the tools are already installed:

```sh
promtool check config "$state/prometheus.yml"
promtool check web-config "$state/prometheus-web.yml"
```

To preview the empty dashboard, use two foreground shells with the same `state` and `umask 077`. For `GRAFANA_HOME`, use the existing Grafana distribution's home directory. If choosing other ports, pass `--prometheus-port` and `--grafana-port` at provision time and use the corresponding loopback port in the Prometheus command and browser URL. Leave authentication enabled and do not expose these HTTP listeners beyond loopback.

```sh
prometheus --config.file="$state/prometheus.yml" \
  --web.config.file="$state/prometheus-web.yml" --web.listen-address=127.0.0.1:19090 \
  --storage.tsdb.path="$state/prometheus-data" \
  --storage.tsdb.retention.time=7d --storage.tsdb.retention.size=512MB
```

```sh
grafana server --homepath "$GRAFANA_HOME" --config "$state/grafana.ini"
```

Sign in at `http://127.0.0.1:13000` as `admin` with the Grafana password from your protected file. Open **Strata (and vLLM)**, UID `strata-serving`. Keep Prometheus and worker passwords out of the browser. The retention limits apply to TSDB blocks; allow disk headroom for the WAL, active head and compaction as well as Grafana data and logs.

## Live compatibility check and opt-in

Do not run this step without separate operator approval, Astra's recovery confirmation, a verified idle window and verified ownership of the pinned worker. Leave monitoring off during qualification. The Strata checkout is reference source, not a compatibility guarantee.

1. Stop the offline preview. Set `worker_port` to the verified **private loopback worker** port and `worker_key_file` to its protected bearer key file. Do not select the picker port. Run this one-shot check:

   ```sh
   python3 -m monitoring.setup preflight --worker-port "$worker_port" --worker-key-file "$worker_key_file"
   ```

   It uses authenticated **GET `/metrics` with `Accept: text/plain`**, without redirects or proxies, and checks content type and expected families. It only reports fixed diagnostics and missing optional family names. `/metrics/prometheus` is a different llama-server-style endpoint; no fallback to it, and no assumption that a llama.cpp fallback supports this dashboard. A failing check means stay disabled.
2. Repeat the provisioning command using a **new** private `state` directory, `--worker-key-file "$worker_key_file"` and the additional flags `--enable-scrape --worker-port "$worker_port"`. It checks the worker again before it writes a target. Provisioning alone does not start anything. Start Prometheus and Grafana with the foreground commands above only when authorized; use the upstream **15 s** scrape interval. Validate the pinned worker and observation overhead under the separately approved off/on/off workflow before leaving collection on.
3. Read **Scrape / schema** first. **Down** means the configured target's scrape failed; **Up · unsupported schema** means it scraped, but expected series are missing; **Up · supported schema** still does not imply the engine is loaded or busy. **Current engine state** distinguishes `idle`, `unloaded`, `reading`, and `generating`. Missing optional series (batch slots, GPU telemetry, last-request expert cache) are gaps, not zeros. A ratio with no lookups or drafts is undefined, and a percentile needs observed requests. Start-up and quiet periods can also have too few samples to plot a rate.

Throughput is completed-request counter throughput in tokens/s; the engine rates are separate live gauges. TTFT and duration p50/p95 are worker-side seconds; TTFT starts at the worker's request timer and ends at its first engine token, not at delivery to the client. Inter-token latency uses the worker's per-request mean decode gap weighted by the number of gaps, not measured per-token network latency. Prompt cache reuse and MTP acceptance are fractions; the expert cache hit rate is a different measure. GPU memory is in bytes. Prometheus retains only listed aggregate families and fixed schema labels (state, GPU index and histogram boundary where applicable); `strata-worker` is a fixed monitoring label, **not** a model name or inferred picker alias.

## Sealed picker mode

With `picker-qwen4-metrics-v1` active on Qwen4 Strata use the native preflight and provisioning above. The worker returns text only at `/metrics`, and only timing and token metadata at `/metrics?requests=all`. Use the [collector](../README.md) for private history. Stop its watch process before changing workers or running qualification.

Before that release or after rollback, the native picker denies `/metrics`. Keep the Strata scrape and request collector disabled. After recovery and ownership checks, provision a fresh **no-target** state as above using the real protected worker key. Run `python3 -m monitoring.sealed configure "$state"` once, then `promtool check config "$state/prometheus.yml"`. Start `python3 -m monitoring.sealed serve "$state"` alongside Prometheus and Grafana. Bind the exporter lifetime to `picker-local.service`; stop before switches and qualification. This separate dashboard (`picker-health`) reads only authenticated `/slots` and GPU 0 via `nvidia-smi` every 15 seconds. The exporter requires its own generated bearer on loopback port 19091. GPU values cover the device, not just this worker. Slot snapshots can miss short requests. Neither generated token rate nor latency nor individual requests can be inferred.

For persistent services use the target above, not a picker restart.

## Pause, remove, or roll back

Stop Prometheus with Ctrl-C to stop scraping immediately, and stop Grafana with Ctrl-C to close its local UI. No serving restart, unit edits, or picker switch is needed. Do not restart Prometheus with an active target until the operating gate permits it. To remove monitoring data or replace a credential, stop both, remove only the dedicated `state` directory and generated `secrets` directory after checking the paths, and reprovision to a fresh directory if needed. Do not remove the original worker key, serving files, or other observability state.

# Local inference evidence

Use Python 3.10+ from this directory. The report is a private snapshot, not a live site. The [monitoring setup](monitoring/) covers Prometheus and Grafana. Neither component is required for importing experiments.

## Offline demo

Use a new private directory. This example creates synthetic evidence only, with no worker or GPU access.

```sh
python3 -m unittest test_observe test_campaigns
state=$(mktemp -d)
python3 - "$state" <<'PY'
import sys
from pathlib import Path
from observe import database, ingest
from test_campaigns import demo
from test_observe import history
root = Path(sys.argv[1])
(root/'example').mkdir()
demo(root/'example')
db = database(root)
ingest(db, 19091, history(), 7, 5000)
db.close()
PY
python3 observe.py --state "$state" import-run "$state/example"
python3 observe.py --state "$state" report
printf 'Open %s/report.html locally\n' "$state"
```

Open the file in a browser. Filter by arm or finish, click a heading to sort, and page through the rows. Use `python3 observe.py --state "$state" purge` to clear the index and report; source evidence is never removed.

## Completed campaigns

Run `python3 observe.py import-run /absolute/completed/run` only after recovery. Select a single run directory, not the research tree or a symlink. Use the same path for reimports. Run `python3 observe.py report` after imports and collection to refresh `~/.local/state/strata-observe/report.html`. The run key is a shortened path fingerprint. Check the original decision and receipts before acting: the index is disposable, not release authority. Compare only matching controls, candidate, workload and sample conditions. A missing or unverified control cannot establish a win. No automatic selection or promotion.

## Automatic discovery

The [research timer](monitoring/README.md#inference-research) scans the
operator-configured research directory after handback. It reads completed
epoch ledgers with restoration and decision evidence, historical deep256 panels
with recovery receipts, the digest-pinned offline replay, completed parallel
worker summaries and archived hashed brackets. Epochs 16 and 18 are documented
blocked windows, not successful comparisons. A completed worker summary does
not attest recovery. Unsupported formats, incomplete arms and torn ledgers do
not establish wins. New `campaign-*`, `phase*-*` and `qualification-*` roots can
also use the existing ledger importer formats. No arbitrary recursive search.

Finalized roots are assumed immutable. After correcting evidence or updating
adapters, run `python3 -B research.py --root "$RESEARCH_ROOT" --refresh` to reread detected roots; use
`python3 -B observe.py report` for an updated standalone HTML export. The timer
does not publish the HTML or request history. Stop the timer before purging:
a later scan will rebuild the research index. Purging SQLite does not delete
Grafana's provisioned `native/dashboards/research.json` or dashboard history.

## Optional collection — separate approval required

The [persistent monitoring target](monitoring/README.md#persistent-installation) runs `collect --watch --picker` when enabled. Do not start a second collector. The picker mode follows compatible workers across handoffs. Stop the target before qualification or purging the index. The manual commands below are for standalone workers.

Wait for the qualification owner to confirm recovery and verify ownership and idle state per host procedure. Check the pinned worker, not just the development checkout. Do not collect during qualification. Use only a trusted local Strata worker, not the picker or a fallback. Follow the monitoring preflight for the aggregate endpoint. For JSON history use a protected file containing only the worker bearer (mode 0600); omit `--key-file` only for an unauthenticated loopback worker.

```sh
python3 observe.py collect --once --key-file "$WORKER_KEY_FILE"
python3 observe.py report
# After checking the report and approving overhead, foreground polling:
python3 observe.py collect --watch --key-file "$WORKER_KEY_FILE" --days 7 --rows 5000
```

`--port` defaults to 8080 on 127.0.0.1. The collector requests JSON `/metrics?requests=all` every 15 seconds plus fetch time. It does not follow redirects or use proxy settings. A failed poll backs off to at most five minutes. Check the snapshot time, stale flag and history warnings. Counters and overlapping history detect some but not all gaps. The worker keeps a finite history; requests between polls can disappear. First engine token is not client TTFT. This does not reconstruct agent spans. For local dashboard links pass `report --grafana http://127.0.0.1:3000/d/UID/slug` with the actual dashboard path. Each link adds a minute on either side of the request; it does not identify a campaign.

For activation, agree on overhead limits first. Under the guarded host workflow compare off/on/off with matched prompts, cache state and concurrency. Check latency, throughput, CPU, RAM and disk growth. Keep disabled if compatibility or budget is uncertain.

## Stop and rollback

Stop foreground collection with Ctrl-C and stop the optional monitoring processes before a qualification lease. No serving restart is needed. Age and row caps apply to requests at successful ingestion, not to saved HTML or campaigns. Keep the private state directory outside Git. With writers stopped, `python3 observe.py purge` clears the default SQLite contents and report; remove any separately exported snapshots yourself. Remove the optional monitoring state separately per its instructions. Never delete original evidence.

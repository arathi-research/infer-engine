# Autoresearch /loop (local monitored shell)

Stop-when-improved loop for `scripts/autoresearch-long-ram.sh`. Uses the Cursor **loop** skill’s **monitored shell output** path (local IDE — not cloud subscription timers).

## Goal

Raise `long-ram` usable gen tok/s to **≥ 6.72** (+20% over ~5.6) with needle PASS. Max **8** iterations or **72h**. Always end on **`daily`**.

## Arm once

1. Check terminals for an existing `AGENT_LOOP_TICK_longram` / `AGENT_LOOP_WAKE_longram` loop — do not duplicate.
2. Prefer **dynamic wake** (candidates often take >20m with restart + ~41k needle):

```bash
# After each candidate completes, the agent re-arms:
sleep 5
echo 'AGENT_LOOP_WAKE_longram {"prompt":"Run next scripts/autoresearch-long-ram.sh candidate; if SUCCESS or budget exhausted, stop this loop and restore daily."}'
```

Fixed 20m alternative (plan default):

```bash
while true; do
  sleep 1200
  echo 'AGENT_LOOP_TICK_longram {"prompt":"Run next scripts/autoresearch-long-ram.sh candidate; if SUCCESS or budget exhausted, stop this loop and restore daily."}'
done
```

3. Start the background shell with `notify_on_output` pattern `^AGENT_LOOP_TICK_longram` or `^AGENT_LOOP_WAKE_longram`.
4. **Run one candidate immediately** (`./scripts/autoresearch-long-ram.sh next`) before the first sleep.
5. Each tick: exactly one `next`; on SUCCESS or budget exhaust → kill loop PID, confirm `daily`, write `docs/autoresearch-result.md`.

## Manual driver

```bash
cd ~/app/infer-server
./scripts/autoresearch-long-ram.sh reset          # optional fresh queue
./scripts/autoresearch-long-ram.sh replay-baseline  # optional lock check
./scripts/autoresearch-long-ram.sh next           # one candidate family
./scripts/autoresearch-long-ram.sh status
./scripts/autoresearch-long-ram.sh finish         # force result + daily
```

## Stop

Kill the tracked sleeper/loop PID; do not re-arm. Run `./scripts/autoresearch-long-ram.sh finish` if OUTCOME is still empty.

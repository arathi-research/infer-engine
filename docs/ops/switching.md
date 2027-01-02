# Switch the live Glimmer or Qwen4 preset

A switch replaces the **shared** GPU worker. It does not change the [sealed
boot selection](../architecture.md) or anyone's OMP configuration.

1. [Check status](serving.md#check-the-active-preset). If the requested preset
   is already active and healthy, use it without switching.
2. Coordinate with other users and campaign owners. Drain requests before
   switching. A switch may interrupt sessions; `busy: false` is not proof of
   idle slots.
3. Choose a **canonical ID** from the [preset catalog](../qualified/presets.md).
   Use `local` even for Qwen4 Strata. The `strata` subcommand targets a
   different model family.

## Select the boot preset now

Run as the operator on the serving host using the installed scripts. The example selects
`glimmer-solo` (one 262,144-token slot). Use `glimmer-30b-ngram-2x256k`
for Duo or `qwen4-strata-256k` for the previous Qwen4 default.

```bash
scripts=~/app/infer-server/scripts
preset=glimmer-30b-dflash-256k
env -u QWEN4_TRIAL_ARM -u QWEN4_STRATA_ARM \
  "$scripts/switch-engine.sh" local "$preset" &&
  python3 -B "$scripts/picker-local.py" idle "$preset"
```

Require both commands to succeed. Recheck `/status` for the expected
`active_preset`, `active_alias`, slot count and context before resuming
traffic. Do not rely on a fixed startup delay. If the handoff is refused,
check [ownership, locks and resources](floors-and-locks.md). Do not force a
restart, edit `.engine-state`, wrap the command in `flock` or pass the
internal `--switch-lease` option.

The authenticated picker also accepts `POST /switch-preset` with
`{"preset":"glimmer-30b-dflash-256k"}`. HTTP **202** means accepted, not ready:
check the switch result and idle state as above. Sending chat with a different
alias does **not** perform a switch.

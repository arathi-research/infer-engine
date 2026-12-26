# Public epoch 35 · Offline decision replay

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/35) · [Reader](../../../research/qwen4/run_deep256_decision_replay.py) · [Draft decisions](../../../research/qwen4/deep256_replay_drafts.py) · [Route decisions](../../../research/qwen4/deep256_replay_routes.py)

## Design

Can we check a scheduling or placement idea against saved work before spending another GPU window? Start with a CPU-only replay of recorded decisions, not a simulator of model logits. No model files, prompt text, service access, worker starts, profiling or GPU reservations. No command in the evidence is executed. Run both inputs twice and require identical aggregate reports.

Use the published plan, journal and rejected-window fingerprints from [draft scheduling](public-31.md) and [expert placement](public-32.md). Bind the plan to the journal and the per-arm files to the published evidence digest. Reject inconsistent receipts, missing or extra arms, changed settings, mixed generations and unfinished releases. Preserve the original rejection: neither timing bracket can support a performance conclusion.

- **Writers.** Reconcile each request with the original prompt, answer digest format, completion counts and grading receipts. Recount verified solves without re-executing generated code. For each of 22 writers per arm, check routed entries = (generated + offered − accepted) × 40 layers × 8 experts. This check is specific to the uncached, full-routing recipe. Exclude warm-up and tool calls from these totals.
- **Drafts.** Recompute schedule fingerprints, widths, source totals and emitted lengths from the six reduced writer traces on each side. Compare only through the first different choice, different acceptance or shorter trace. Equal accepted counts do not prove equal tokens. The delimiter and flush are not scored.
- **Placement.** Request totals can verify actual offloaded entries but cannot identify which distinct experts co-occurred. A separate route stream carries the layer, verification width, ordered distinct experts, row counts and residency. Its independently supplied digest and window count must match. Replay CPU-only, fixed share and minimum-one assignment on the same stream. A planned read assumes eligible layers and sufficient staging and pinning, not an observed transfer.

## Independent reference

Check the pinned Strata `PcieModel::pick` with learned balancing disabled. For each count from zero to 96 distinct misses, compare integer selection at 0, 0.15 and 1.0; separately check `STRATA_PCIE_MIN1`. The portable [synthetic sweep](../../../research/qwen4/test_deep256_decision_replay.py) covers these counts and repeats a two-miss case where each expert serves twelve rows. Never substitute this fixture for historical routing.

# Public 139 · Public trigger regret on generated first answers

[Issue #139](https://github.com/arathi-research/infer-engine/issues/139) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/4a9975ff4643914afb7cbaab6fde75b56f731ba7) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52558183240)

**Retain.** None of the 48 first answers passed the public checks while failing the independent checks. The extra probe would have routed no additional requests; its rescue rate remains unknown.

## Matched public trigger comparison

Use the first full and short attempts on each of 12 fresh tasks from each of the two [public 137](public-137.md) starts. Each row covers six tasks; repeated starts are not extra independent problems. Exclude the historical regression, retries and bookends. Charge only the observed first attempt, never an imagined retry. Baseline escalates on public failure; the alternative would also escalate on a public pass followed by a failed [fixed boundary probe](public-133.md). The probe was diagnostic, not part of routing.

| Start | Group | First | Inputs | Outputs | Public fails | Silent | Extra | Flagged silent | Correct reroutes | Left silent | Precision | Extra precision | Silent coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | dispatch | full | 12452 | 997 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| S1 | dispatch | short | 2042 | 993 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| S1 | settlement | full | 22328 | 1777 | 3 | 0 | 0 | 0 | 0 | 0 | 100.0% | — | — |
| S1 | settlement | short | 3440 | 1761 | 5 | 0 | 0 | 0 | 0 | 0 | 100.0% | — | — |
| S2 | dispatch | full | 12452 | 992 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| S2 | dispatch | short | 2042 | 993 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| S2 | settlement | full | 22328 | 1800 | 4 | 0 | 0 | 0 | 0 | 0 | 100.0% | — | — |
| S2 | settlement | short | 3440 | 1765 | 6 | 0 | 0 | 0 | 0 | 0 | 100.0% | — | — |

Silent means public pass and independent failure. Extra is the additional calls this trigger would initiate, correct reroutes the independently verified first answers it would send back. Precision counts incorrect answers among all flagged attempts; extra precision restricts to newly flagged attempts. A dash means no denominator. Under public-only, precision is the same on these rows, with zero silent misses; 18/48 first attempts were publicly wrong. Independent verdicts do not enter either trigger.

## Decision

Do not add this probe to routing on this evidence. All 18 public failures were on settlement, **11/12 short versus 7/12 full** across the two starts. Both triggers flagged exactly the same attempts, with no correct reroutes. Neither domain exposed a silent short failure, so ≥50% coverage with zero correct reroutes cannot be demonstrated. Detecting 10/12 constructed mutations is not a measured improvement on generated repairs. Concentrate on avoiding unnecessary short calls when a full repair is needed. No deployment, rate estimate or inference traffic.

## Reproduction

Run [`deep256_trigger_regret.study`](../../../research/qwen4/deep256_trigger_regret.py) on the original private public 137 directory. The [input reader](../../../research/qwen4/deep256_dual_inputs.py) checks the source plan, journal and evidence against their frozen pins. This is an offline comparison, not another reservation. No timing is authorized. The focused local checks passed (41 tests); portable CI also passed on the measured revision.

- Source plan SHA-256: `88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c`
- Source journal SHA-256: `a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a`
- Source evidence SHA-256: `76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93`
- Probe plan SHA-256: `c0255e966cd70167f4ca71b2e5ee6b02d58014e1986863594cede5e97dd5f086`
- Aggregate SHA-256: `0187277e833d6b97bcbd337b18fb43cf9e85549befacdd34e3df0d1afa9e18cb`

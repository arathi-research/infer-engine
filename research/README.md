# Inference research

[Qwen4 harnesses and offline tests](qwen4/README.md) · [Results and evidence index](../docs/research/INDEX.md) · [Runtime architecture](../docs/architecture.md)

## What belongs where
Research scripts that use the data volume require `INFER_DATA_DIR` to be set to its canonical absolute path. For GPU work it must be the same root used by the deployed coordinator and GPU guard; do not create an independent lock directory. Set `INFER_OMP_PROVIDER` to the configured OMP provider name (the examples use `infer`).

| Location on the serving host | Contents |
| --- | --- |
| `~/dev/infer-engine/research/qwen4/` | Versioned experiment drivers, workloads, graders, CUDA build and profiling tools |
| `~/dev/infer-deploy/` | Separately managed deployment and recovery tools, not included in this repository |
| `$INFER_DATA_DIR/qwen4-trial/optimization/` | Private campaigns, coordination, fixtures, raw samples, reports and isolated builds |
| `$INFER_DATA_DIR/qwen4-trial/strata/` | Engine checkout, toolchain and pinned serving assets |
| `$INFER_DATA_DIR/models/` | Model weights and packs |
| `$INFER_DATA_DIR/inference-skill-20261117/` | Sealed picker releases and lock files |

Pass canonical paths to guarded commands: a symlink can fail identity checks.

## One issue and one PR per epoch

1. [Open an optimization epoch](https://github.com/arathi-research/infer-engine/issues/new?template=epoch.yml) **before measuring**. The GitHub issue number is the epoch ID. Freeze the hypothesis, controls, primary metric and stop conditions there. Claim the issue before booking infer.
2. Branch from current `main` as `epoch/<issue>-<slug>`. Push the first commit and open a draft PR using the [epoch template](../.github/PULL_REQUEST_TEMPLATE/epoch.md). Add the `epoch` label and a standalone `Closes #<issue>` line. Use the same issue for reruns, not for a different hypothesis.
3. Run the [offline checks](qwen4/README.md) first. Use the guarded, exclusive host workflow for measurements. Post a short issue comment when reserving and releasing the GPU; GitHub does **not** acquire the lease. Stop on ownership drift. Never upload raw prompts, credentials, weights, profiler dumps or machine logs.
4. Add `docs/research/epochs/public-<issue>.md` to the PR. The `public-` prefix distinguishes new issues from historical reports with the same number. Include configuration and hashes, workload and sample counts, controls on both sides, quality, latency, throughput, safety minima, uncertainty, interrupted attempts, a sanitized evidence reference, recovery and verdict. Link the report from the [index](../docs/research/INDEX.md). Keep unsuccessful candidates isolated from serving code.
5. Apply exactly one PR label and mark ready for review: `result: retain` keeps production unchanged, `result: blocked` records why no valid comparison was possible, `result: qualify` requests a separate release review. Merge evidence even for negative results. GitHub closes the linked issue on merge. Open a new issue for the next hypothesis.

[Research CI](../.github/workflows/research.yml) runs CPU-only stream, grading and decision tests on GitHub-hosted runners. For epoch PRs it checks the open issue and, once ready, the result label and changed report. Green CI is not GPU qualification. A qualifying result still needs a separate deployment review with the pinned artifact, rollback plan and live acceptance. Deployment is separately managed and not included here; merging this repository never deploys to infer.

## Evidence rules

- Keep the implementation and focused tests here. Do not copy a running campaign or its caches into the checkout.
- Freeze inputs, record the effective configuration and compare a candidate between two independent controls. Keep the hardware, prompts, token budgets and cache conditions fixed.
- Summarize measured results and failures in the [research index](../docs/research/INDEX.md). Add one entry to the [epoch changelog](../docs/research/CHANGELOG.md) with the change, outcome, report and measured commit. Record stopped and negative experiments too. Keep receipt locations, full logs, model answers and Nsight reports on the private data volume.
- A research win does not authorize a live change. Reviewed releases are handled by the separately managed deployment process, which is not included here.

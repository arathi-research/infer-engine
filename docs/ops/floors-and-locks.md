# Resource floors and locks

## Qwen4 qualification on the RTX 3090

| Resource | Required during qualification |
|---|---:|
| Free VRAM | ≥ 1,536 MiB |
| Host `MemAvailable` | ≥ 8 GiB |
| Worker cgroup swap | 0 bytes |

These are measured limits, not launch flags. For example, the 256K recipe
requests a 2,048 MiB VRAM reserve; the four-slot recipe requests 2,304 MiB.
Neither setting guarantees free memory under load.

## Ownership

Use the [guarded switch](switching.md). Do not take its locks manually.
Exclusive campaigns acquire the GPU lock before the switch lock; chat requests
share the switch lease during dispatch and streaming.

| Mechanism | Path on the serving host |
|---|---|
| GPU campaign lock | `$INFER_DATA_DIR/inference-skill-20261117/.next128-gpu-campaign.lock` |
| Engine handoff lock | `~/app/infer-server/.engine-state.switch.lock` |
| Qwen4 campaign notes, **not a lock** | `$INFER_DATA_DIR/qwen4-trial/optimization/COORDINATION.json` |

If a guard reports active clients, lock contention, unknown ownership or
deployment drift, stop and resolve the cause with the owner. Never delete
lock files or kill a worker to bypass the guard.

Keep weights, trial builds and receipts on `the private data volume`, outside the
checkouts. The [storage map](../architecture.md#where-files-belong) identifies
pinned assets that must not be moved during cleanup.

# infer-engine architecture

On the serving host, clients talk to the picker on **`:8090`**, not to the GPU worker.
For Glimmer and Qwen4 the picker resolves an alias, checks the selected worker
and forwards the request to **`127.0.0.1:8080`**. A chat request never loads
a different local preset. See [serving and status](ops/serving.md).

## Boot, live selection and deployment

- **Boot:** [`strata-default.service`](../systemd/strata-default.service) selects
  `glimmer-30b-dflash-256k` (`glimmer-solo`) before the router starts.
  Release `picker-glimmer-v1` provides one 262,144-token slot by default.
- **Live:** [switching](ops/switching.md) replaces the shared worker without
  changing boot. `qwen4-coder` is an optional **four-slot** preset, not a
  synonym for the default. See the [preset catalog](qualified/presets.md).
- **Deployment:** a seal updates the tracked files and appends a release
  receipt. A commit alone does not deploy. Editing sealed files in place can
  block the next handoff with `deployed picker drift`.

## Where files belong

The GitHub repository is named **infer-engine**. Keep the local directory name
**infer-server**: the units and release checks depend on these paths.

| Path on the serving host | Contents |
|---|---|
| `~/dev/infer-server` | [infer-engine](https://github.com/arathi-research/infer-engine): [runtime source](../scripts/README.md), [units](../systemd/), docs and [research harnesses](../research/qwen4/) |
| `~/dev/infer-deploy` | Separately managed deployment tooling, not included in this repository |
| `~/app/infer-server` | Sealed install and local state, not a checkout |
| `$INFER_DATA_DIR/models` | Model weights, packs and tokenizer assets |
| `$INFER_DATA_DIR/glimmer-trial` | Glimmer target and DFlash weights under `weights/`; measured llama.cpp and CUDA libraries under `runtime/b13559/` |
| `$INFER_DATA_DIR/qwen4-trial/strata` | Pinned Qwen4 Strata engine, server bundle and converted 256K draft |
| `$INFER_DATA_DIR/inference-skill-20261117` | Release chain (`picker-*/release.json`), also exposed as `a local releases alias` |
| `$INFER_DATA_DIR/qwen4-trial/optimization` | Campaign runs and reports, also exposed as `a local research alias` |

Weights, run outputs and release receipts stay outside both repositories.
Both `glimmer-trial` and `qwen4-trial` contain **live dependencies**; do not treat them as scratch space.
See the [research index](research/INDEX.md) for published summaries. Set
`INFER_DATA_DIR` to the canonical data root used by the deployment when following
the paths above.

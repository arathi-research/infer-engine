# Runtime scripts

Set `INFER_DATA_DIR` to the existing absolute path of the dedicated data
directory before starting services or running the scripts. The expected campaign
subtree is `inference-skill-20261117` beneath it. Configure the same value in
the systemd user manager environment and interactive shells; GPU handoff and
campaign guards reject missing or mismatched roots. Existing evidence and
configuration files must refer to the selected directory.

Historical qualification evidence is not included in this repository. For
SGLang admission, set `INFER_SGLANG_EVIDENCE_PINS` to the absolute path of the
original private `quality-sglang-evidence-pins.json`, and
`INFER_SGLANG_EVIDENCE_BUNDLE` to an absolute path to a private JSON object
with keys `final`, `comparison`, `q2`, `failed`, and `anchors`. The first four
are the original directory names directly beneath the data campaign subtree;
`anchors` is the complete original qualification anchor mapping, including
the additional campaign and client entries. Set
`INFER_SGLANG_EVIDENCE_BUNDLE_SHA256` to the trusted SHA-256 of that JSON file.
The checker independently verifies the original anchor mapping and inventory
hashes; missing or changed evidence fails admission. Retain the original
private source and evidence to construct this bundle; neither this repository
nor these settings recreate missing evidence.

The historical context checks require absolute paths in
`INFER_IQ_CONTEXT_ARCHIVE` and `INFER_SC_CONTEXT_ARCHIVE`. Hybrid picker
recipes require `INFER_MAYA_CONFIG`, `INFER_STRICT_AUTH`, and, for the selected
EXL3 recipe, `INFER_EXL3_3_ARCHIVE` or `INFER_EXL3_4_ARCHIVE`. Stock picker
verification additionally requires `INFER_STOCK_INSTALLATION_RECORD` and
`INFER_AUTH_ADMISSION`. `sc4-session start` requires `INFER_SC4_PRIOR`.
All paths must reference the original pinned artifacts; the hash and safety
checks remain in force. Set required variables in the systemd user manager
environment as well as the invoking shell when services execute these tools.
The public SGLang launcher differs from the historically admitted launcher;
it must be resealed and requalified before deployment. The historical
admission check rejects the changed launcher rather than bypassing that seal.

For client access, start with [serving and status](../docs/ops/serving.md).
For a live change, follow the [guarded switch procedure](../docs/ops/switching.md)
using `~/app/infer-server/scripts`, **not** this checkout. The boot
preset is `glimmer-30b-dflash-256k` (`glimmer-solo`); switching does not change boot.

## Sealed entry points

Keep these paths fixed. The release chain checks the tracked files in the
source and installed trees. Changes require a [sealed deployment](../docs/architecture.md),
not a manual copy.

| File | Role |
|---|---|
| [context-router.py](context-router.py) | Authenticated API on `:8090`, aliases and routing |
| [picker.html](picker.html) | Picker UI |
| [picker_library.py](picker_library.py) | Preset catalog and asset availability |
| [picker-local.py](picker-local.py) | Managed worker lifecycle, verification and idle checks |
| [picker_local_native.py](picker_local_native.py) | Native launch recipes and loopback backend configuration |
| [quality-runtime.py](quality-runtime.py) | Release integrity and handoff gates |
| [switch-engine.sh](switch-engine.sh) | Serialized engine and preset handoff |
| [strata-default.service](../systemd/strata-default.service) | Boot selection before the router starts |

## Other tools

- [handoff_resources.py](handoff_resources.py) and [picker_paging.py](picker_paging.py)
  support [ownership and memory checks](../docs/ops/floors-and-locks.md).
- `eval-quality.py`, `quality-*`, `quality_*` and `coding_cpu_*` include
  qualification and campaign tooling. The installed tree is not a full copy
  of the checkout.
- `bench-*`, `smoke-*`, `switch-model.sh` and `switch-context.sh` include
  older workflows that may change the running service. They are **not**
  Qwen4 status checks or preset selectors.

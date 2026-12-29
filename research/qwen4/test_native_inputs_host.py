"""Host only, no inference:
python3 -B test_native_inputs_host.py OUT PACK STRATA_SOURCE_ROOT PROFILE [SOURCE_SHA MODEL_SHA]

OUT is the trusted diagnostics build directory; PROFILE is the complete STRP file.
Without owner hashes, source and model are synthetic test identities only.
"""
import hashlib
from pathlib import Path
import secrets
import sys

import native_coding
import native_inputs


def main(out, pack, root, profile, source='0' * 40, model='0' * 64):
    executables = dict(reference=out / 'infer-reference', native=out / 'infer-diagnostic')
    binaries = {}
    for role, path in executables.items():
        with path.open('rb') as binary:
            binaries[role] = hashlib.file_digest(binary, 'sha256').hexdigest()
    reference = native_coding.Reference(pack, root)
    raw = profile.read_bytes()
    plan = native_inputs.make_plan(source, binaries, model, raw, secrets.token_hex(6), reference)
    native_inputs.preflight(plan, raw, reference, executables, pack)
    print('Native diagnostic tokenizer parity: two binaries, five requests each; no inference')


if __name__ == '__main__':
    if len(sys.argv) not in (5, 7):
        raise SystemExit(__doc__)
    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:5]), *sys.argv[5:])

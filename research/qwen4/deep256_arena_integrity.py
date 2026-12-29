"""Offline native arena identity and sampled payload checks, not a live arena attestation."""
import os
from pathlib import Path
import random
import subprocess
import sys
import stat

import deep256_campaign_arithmetic as arithmetic
import deep256_campaign_down as down
import deep256_campaign_guard as guard
from deep256_panel import need
import deep256_revision_diagnostic as diagnostic

JOURNAL = '1ea6009a8bbb95acaee9606d1e4a84464c828b26eac5160822a6cc09ea59f0c0'
PLAN = '956af702649c6963bffbf0462d283847f7fed4483afa8d4cad8c5293a4d13bc0'
EVIDENCE = 'dff50496e5a39a90648daa2f6b06ea26c26af8a7f81c3d28f95b50f3b45c6244'
SEED = 173
CHUNK = 64 * 1024


def _stamp(path):
    need(path.is_absolute() and path.resolve(strict=True) == path, 'aliased input path')
    s = path.stat()
    need(stat.S_ISREG(s.st_mode), 'input is not a regular file')
    return [str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _bound(path, record, digest):
    need(isinstance(record, dict) and record.get('sha') == digest and
         record.get('stamp') == _stamp(path), 'input identity drift')


def _read_exact(fd, length, offset):
    data = os.pread(fd, length, offset)
    need(len(data) == length, 'short input read')
    return data


def _scatter(source_fd, starts, sizes, expert):
    blob = bytearray(sum(sizes))
    role_offset = 0
    for start, size in zip(starts, sizes):
        blob[role_offset:role_offset + size] = _read_exact(source_fd, size, start + expert * size)
        role_offset += size
    return blob


def _check_blob(source_fd, blob, descriptors, sizes, expert, chunk):
    need(len(blob) == sum(sizes), 'wrong scattered blob size')
    role_offset = compared = 0
    for (start, pitch), size in zip(descriptors, sizes):
        for offset in range(0, size, chunk):
            n = min(chunk, size - offset)
            original = _read_exact(source_fd, n, start + expert * pitch + offset)
            need(memoryview(blob)[role_offset + offset:role_offset + offset + n] == original,
                 'scattered payload differs from original tensor')
            compared += n
        role_offset += size
    return compared


def _compare(source_fd, rows, tensors, experts, sizes, selections, *, chunk=CHUNK):
    """Scatter layout spans, then independently compare GGUF-described tensor slices."""
    need(type(chunk) is int and chunk > 0 and len(sizes) == 3 and
         all(type(x) is int and x > 0 for x in sizes) and
         len(rows) == len(tensors) == len(selections), 'invalid comparison geometry')
    compared = 0
    for starts, descriptors, picked in zip(rows, tensors, selections):
        need(len(starts) == len(descriptors) == 3 and
             all(type(x) is int and x >= 0 for x in starts) and
             all(len(d) == 2 and type(d[0]) is int and d[0] >= 0 and
                 type(d[1]) is int and d[1] > 0 for d in descriptors) and
             len(picked) == len(set(picked)) and
             all(type(e) is int and 0 <= e < experts for e in picked), 'invalid sample coordinates')
        for expert in picked:
            blob = _scatter(source_fd, starts, sizes, expert)
            compared += _check_blob(source_fd, blob, descriptors, sizes, expert, chunk)
    return compared


def _inputs(source):
    result = diagnostic.diagnostic(source, journal_sha256=JOURNAL, plan_sha256=PLAN)
    need(result['evidence_sha256'] == EVIDENCE, 'different revision evidence')
    plan_path = source / 'plan.json'
    plan = down._json(plan_path.read_bytes())
    need(guard.digest(plan) == PLAN, 'plan changed')
    argv, inputs = plan['argv'], plan['inputs']
    need(isinstance(argv, list) and argv.count('--native') == 1 and argv.count('--pack') == 1,
         'ambiguous native arguments')
    native = Path(argv[argv.index('--native') + 1])
    pack = Path(argv[argv.index('--pack') + 1])
    layout = pack / 'native_experts.txt'
    # The reader's unique pinned plan entry avoids assuming an installed root.
    candidates = [Path(p) for p, r in inputs.items() if isinstance(r, dict) and
                  r.get('sha') == down.PINS['gguf_reader'] and p.endswith('/gguf_reader.py')]
    need(len(candidates) == 1, 'ambiguous GGUF reader')
    reader = candidates[0]
    for path, digest in ((native, arithmetic.NATIVE_GGUF), (layout, down.PINS['native_layout']),
                         (reader, down.PINS['gguf_reader'])):
        _bound(path, inputs.get(str(path)), digest)
    need(len({tuple(_stamp(p)[1:3]) for p in (native, layout, reader)}) == 3, 'aliased inputs')
    need(down._digest(layout) == down.PINS['native_layout'] and
         down._digest(reader) == down.PINS['gguf_reader'], 'metadata hash drift')
    return native, layout, reader, inputs


def _header(native, reader):
    # The frozen helper parses only descriptors; data_start is the actual aligned prefix.
    return down._json(subprocess.check_output([sys.executable, '-I', '-B', '-c', down._GGUF, reader, native],
                                              timeout=30))


def study(source: Path):
    """Check sampled host scattering; this does not attest a loaded worker's arena."""
    need(isinstance(source, Path), 'invalid source path')
    native, layout, reader, inputs = _inputs(source)
    stamps = {p: _stamp(p) for p in (native, layout, reader)}
    header = _header(native, reader)
    text = layout.read_text()
    evidence = down.layout_evidence(text, header, stamps[native][3])
    rows = [list(map(int, line.split()[5:8])) for line in text.splitlines()[1:]]
    rng = random.Random(SEED)
    selected = [(0, rng.randrange(1, down.EXPERTS - 1), down.EXPERTS - 1)
                for _ in range(down.LAYERS)]
    tensors = []
    for layer in range(down.LAYERS):
        descriptors = []
        for role in down.TENSOR_NAMES:
            entry = header['tensors'][f'blk.{layer}.ffn_{role}_exps.weight']
            need(entry[3] % down.EXPERTS == 0, 'nonintegral expert pitch')
            descriptors.append((entry[2], entry[3] // down.EXPERTS))
        tensors.append(descriptors)
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    with os.fdopen(os.open(native, flags), 'rb') as src:
        s = os.fstat(src.fileno())
        need([s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns] == stamps[native][1:],
             'input changed at open')
        compared = _compare(src.fileno(), rows, tensors, down.EXPERTS,
                            (down.GU_BYTES, down.GU_BYTES, down.DOWN_BYTES), selected)
    # Pin the actual header prefix, not an estimated byte count.
    header_hash = down._digest(native, header['data_start'])
    need(all(_stamp(p) == stamp for p, stamp in stamps.items()), 'input changed during inspection')
    need(compared == down.LAYERS * 3 * down.BLOB_BYTES, 'incomplete sampled coverage')
    return dict(screen=True, layout=evidence, source_sha256=inputs[str(native)]['sha'],
                source_header_bytes=header['data_start'], source_header_sha256=header_hash,
                sample_experts=down.LAYERS * 3, compared_bytes=compared, seed=SEED,
                runtime_arena_attested=False)

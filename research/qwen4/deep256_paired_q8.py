"""Issue 109: one SM86 launch, not one shared activation tile. Never run CUDA."""
from collections import Counter
import hashlib
from pathlib import Path
import random
import re
from struct import Struct

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_sm86 as sm86
from deep256_native_build import Build
from deep256_panel import HERE, Invalid, _json, need

ISSUE, TRACK = 109, 'paired_q8'
PROTOCOL = 'sm86-paired-q8-static-v1'
STOCK, KERNEL = HERE/'deep256_q8_stream.cu', HERE/'deep256_paired_q8.cu'
SYMBOLS = dict(control='deep256_q8_cta256', paired='deep256_q8_pair_cta256')
INPUTS = (STOCK, KERNEL, Path(__file__).resolve(), Path(sm86.__file__).resolve(), Path(down.__file__).resolve())
OBJECT, CUBIN, RESOURCES, SASS, PTXAS = 'paired.o', 'paired.sm_86.cubin', 'resources.txt', 'image.sass', 'build.stderr'
ARTIFACTS = (OBJECT, CUBIN, RESOURCES, SASS, PTXAS)
K, N, T, WARP, THREADS = 2048, 512, 6, 32, 256
ROWS, BLOCKS = THREADS//WARP, N//(THREADS//WARP)
X_RECORDS = T*(K//32)
SHARED = X_RECORDS*(32+4)
Q, D, X, Y = N*K, N*(K//32)*2, X_RECORDS*36, T*N*4
BUFFERS = ((Q, 16), (D, 2), (Q, 16), (D, 2), (X, 4), (Y, 4), (Y, 4))
DELTAS = (16, 8, 4, 2, 1)
FLOAT = Struct('<f')


def projection_row(block, warp):
    """Paired grid's fixed CTA/warp mapping. One lane per warp writes each token."""
    need(type(block) is int and 0 <= block < 2*BLOCKS and type(warp) is int and 0 <= warp < ROWS,
         'outside the fixed paired grid')
    return block//BLOCKS, (block % BLOCKS)*ROWS+warp


def address_contract(addresses):
    """Seven nonoverlapping fixed extents in q0,d0,q1,d1,x,y0,y1 order."""
    need(len(addresses) == len(BUFFERS), 'wrong fixed buffer roster')
    ranges = []
    for address, (size, alignment) in zip(addresses, BUFFERS):
        need(type(address) is int and 0 < address <= (1 << 64)-1-size and address % alignment == 0,
             'invalid packed buffer address')
        ranges.append((address, address+size))
    ranges.sort()
    need(all(ranges[i-1][1] <= ranges[i][0] for i in range(1, len(ranges))), 'overlapping packed buffers')


def _f32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def _stock_value(w, d, x, s):
    # Independent reference: walk chunks by K index, scatter to lanes, then
    # keep just the lower-half dependencies of stock lane zero's XOR tree.
    acc = [0.0]*WARP
    for c in range(K//16):
        lane, b, offset = c % WARP, c//2, 16*c
        dot = sum(w[i]*x[i] for i in range(offset, offset+16))
        acc[lane] = _f32(d[b]*s[b]*dot+acc[lane])
    for delta in DELTAS:
        acc = [_f32(acc[i]+acc[i+delta]) for i in range(delta)]
    return acc[0]


def _paired_value(w, d, x, s):
    acc = [0.0]*WARP
    for lane in range(WARP):
        value = 0.0
        for k_pass in range(K//(WARP*16)):
            c = lane+k_pass*WARP
            dot = 0
            for word in range(4):
                i = 16*c+4*word
                dot += w[i]*x[i]+w[i+1]*x[i+1]+w[i+2]*x[i+2]+w[i+3]*x[i+3]
            scale = _f32(d[c//2]*s[c//2])
            value = _f32(scale*dot+value)
        acc[lane] = value
    for delta in DELTAS:
        acc = [_f32(v+acc[lane ^ delta]) for lane, v in enumerate(acc)]
    return acc[0]


def oracle():
    """Exhaustive output ownership and bitwise host arithmetic on seeded edge rows."""
    owned = [bytearray(T*N), bytearray(T*N)]
    count = [0, 0]
    draws = random.Random(173)
    samples = {0, 7, 8, 255, 256, 503, 504, N-1, *draws.sample(range(9, 255), 3)}

    def quant(rng):
        # Force legal signed extremes at both ends in addition to signed random bytes.
        return (-128, 127, *(rng.randrange(-128, 128) for _ in range(K-4)), 127, -128)

    def scales(rng):
        # Binary16 dyadics, multiples of 2^-11. Their pair product is exact in
        # FP32, and each scale*dot+acc is exact in binary64 before rounding:
        # even four maximum terms fit in 41 integer bits in units of 2^-22.
        return tuple(rng.randrange(-1024, 1025)*2**-11 for _ in range(K//32))

    def weights(p, r):
        rng = random.Random(173+N*p+r)
        return quant(rng), scales(rng)

    inputs = tuple((quant(draws), scales(draws)) for _ in range(T))
    expected = {}
    for p in (0, 1):
        for r in sorted(samples):
            w, d = weights(p, r)
            expected[p, r] = tuple(FLOAT.pack(_stock_value(w, d, x, s)) for x, s in inputs)
    for ordinal in range(2*N):
        block, warp = divmod(ordinal, ROWS)
        p, row = projection_row(block, warp)
        ref = divmod(ordinal, N)
        need((p, row) == ref, 'paired CTA selects the wrong projection or row')
        for j in range(T):
            index = j*N+row
            need(not owned[p][index], 'duplicate paired output write')
            owned[p][index] = 1
        if row in samples:
            w, d = weights(p, row)
            need(tuple(FLOAT.pack(_paired_value(w, d, x, s)) for x, s in inputs) == expected[ref],
                 'paired host arithmetic mismatch')
            count[p] += 1
    writes = [sum(plane) for plane in owned]
    need(writes == [T*N]*2 and count == [len(samples)]*2, 'missing output ownership or oracle case')

    # Exactly adjacent naturally aligned extents are legal; overlapping planes,
    # bad alignment and a range escaping the address space are not.
    base, addresses = 16, []
    for size, alignment in BUFFERS:
        base = (base+alignment-1)//alignment*alignment
        addresses.append(base)
        base += size
    address_contract(addresses)
    invalid_outputs = (addresses[-2]+4, addresses[-2]+1, (1 << 64)-4)
    for address in invalid_outputs:
        try:
            address_contract((*addresses[:-1], address))
        except Invalid:
            continue
        need(False, 'invalid packed output escaped the host contract')
    return dict(unique_writes_per_projection=writes, arithmetic_rows_per_projection=count,
                arithmetic_outputs=2*len(samples)*T, invalid_address_cases=len(invalid_outputs))


def _spills(text):
    names = {symbol: role for role, symbol in SYMBOLS.items()}
    target, rows, current = set(), {}, None
    for line in text.splitlines():
        if m := re.search(r"Compiling entry function '(\w+)' for '(\w+)'$", line):
            role = names.get(m[1])
            if role is not None:
                need(m[2] == 'sm_86' and role not in target, 'unexpected ptxas target')
                target.add(role)
        elif m := re.search(r'Function properties for (\w+)\s*$', line):
            current = names.get(m[1])
        elif current is not None and (m := re.fullmatch(
                r'\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s*', line)):
            need(current not in rows, 'duplicate ptxas properties')
            rows[current] = tuple(map(int, m.groups()))
            current = None
    need(target == rows.keys() == SYMBOLS.keys(), 'missing SM86 ptxas properties')
    return rows


def _static(resource_text, sass, ptxas):
    resources = sm86._resources(resource_text, SYMBOLS)
    need(all(resources[k]['symbol'] == v and 0 < resources[k]['REG'] <= 255 for k, v in SYMBOLS.items()),
         'wrong SM86 resources')
    flags = re.findall(r'^\s*\.headerflags\s+([^\n]+)', sass, re.MULTILINE)
    need(len(flags) == 1 and re.findall(r'(?:^|[\s"])(EF_CUDA_SM\d+)(?=[\s"]|$)', flags[0]) == ['EF_CUDA_SM86'],
         'wrong SM86 disassembly')
    lines = sass.splitlines()
    compiled = sm86.lower(lines, resources)
    spills = _spills(ptxas)

    counts, code = {symbol: Counter() for symbol in SYMBOLS.values()}, None
    for line in lines:
        if (section := down._section(line)) is not None:
            code = counts.get(section)
        elif code is not None and (site := down._SITE.match(line)):
            op = site[2]
            kind = op.partition('.')[0]
            code[kind] += 1
            if op == 'SHFL.BFLY':
                tail = line.partition(';')[0].rsplit(',', 2)[-2:]
                if len(tail) == 2 and tail[1].strip() == '0x1f' and re.fullmatch(r'0x[0-9a-f]+', tail[0].strip()):
                    code['xor', int(tail[0], 16)] += 1

    result = {}
    for role, row in compiled.items():
        ops = counts[row['symbol']]
        stack, stores, loads = spills[role]
        need(stack == row['STACK'], 'ptxas and cubin stack disagree')
        regs, shared = row['REG'], row['SHARED']
        rounded_regs = 8*256*((regs+7)//8)
        rounded_shared = 1024+256*((SHARED+shared+255)//256)
        result[role] = dict(
            registers_per_thread=regs, stack_bytes_per_thread=stack, local_bytes_per_thread=row['LOCAL'],
            static_shared_bytes=shared, dynamic_shared_bytes=SHARED,
            spill_store_bytes=stores, spill_load_bytes=loads, local_load_sites=row['LDL'], local_store_sites=row['STL'],
            block_ceiling=min(16, 1536//THREADS, 65536//rounded_regs, 102400//rounded_shared),
            instruction_sites=row['sites'], instructions_sha256=row['instructions_sha256'],
            signed_dp4a_sites=row['signed_dp4a'], four_dot_chains=row['chains'].get('4', 0),
            xor_shuffle_sites=ops['SHFL'], async_word_sites=ops['LDGSTS'], async_commit_sites=ops['LDGDEPBAR'],
            output_store_sites=ops['STG'],
            stock_arithmetic=(row['dp4a'] == row['signed_dp4a'] == 24 and row['chains'] == {'4': 6}
                              and ops['FMUL'] == ops['FFMA'] == ops['STG'] == 6 and ops['SHFL'] == ops['FADD'] == 30
                              and all(ops['xor', delta] == 6 for delta in DELTAS)
                              and not any(op.startswith(('IMMA', 'CALL', 'ATOM', 'RED')) for op in ops if isinstance(op, str))),
            stock_staging=(ops['LDGSTS'] == 12 and ops['LDGDEPBAR'] == 3 and ops['DEPBAR'] > 0
                           and ops['BAR'] == 1 and row['LDG'] > 0 and row['LDS'] > 0 and row['STS'] > 0),
        )
    return result


def _screen(kernels):
    extra = ('stack_bytes_per_thread', 'local_bytes_per_thread', 'static_shared_bytes',
             'spill_store_bytes', 'spill_load_bytes', 'local_load_sites', 'local_store_sites')
    return (all(row['stock_arithmetic'] and row['stock_staging'] and not any(row[k] for k in extra)
                for row in kernels.values())
            and kernels['paired']['block_ceiling'] >= kernels['control']['block_ceiling'] > 0)


def _launches(*grid):
    blocks = sum(grid)
    unique_x = X_RECORDS*(32+2)  # Q8_1's second header half is not read.
    return dict(launches=len(grid), grid_x=list(grid), threads_per_block=THREADS, total_blocks=blocks,
                weight_addressed_bytes=2*(Q+D), output_addressed_bytes=2*Y, activation_buffer_bytes=X,
                activation_unique_addressed_bytes=unique_x, activation_staged_read_bytes=blocks*unique_x,
                unique_global_addressed_bytes=2*(Q+D+Y)+unique_x, global_scratch_bytes=0)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def study(source: Path, *, expected_sha256=None) -> dict:
    """Audit sealed static artifacts without the installed build or any CUDA tools."""
    source = Path(source)
    guard.private(source, source.parent, ISSUE)
    stage = source/TRACK
    guard.owned(stage, mode=0o700, directory=True)
    receipt = stage/'build.json'
    guard.owned(receipt, mode=0o400)
    raw = receipt.read_bytes()
    seal = _sha(raw)
    need(expected_sha256 is None or expected_sha256 == seal, 'changed static capture seal')
    m = _json(raw)
    need(isinstance(m, dict) and m.get('study_protocol') == PROTOCOL and m.get('track') == TRACK and
         isinstance(m.get('build_env'), dict) and m['build_env'].get('CUDA_VISIBLE_DEVICES') == '' and
         isinstance(m.get('inputs'), dict) and isinstance(m.get('outputs'), dict), 'wrong static capture protocol')
    paths = {str(stage/name): name for name in ARTIFACTS}
    need(m['outputs'].keys() == paths.keys(), 'wrong static artifact roster')
    hashes, text = {}, {}
    for path in INPUTS:
        row = m['inputs'].get(str(path))
        need(isinstance(row, dict) and row.get('header_bytes', -1) is None and
             row.get('sha256') == down._digest(path), 'changed bound study source')
    for key, name in paths.items():
        path = stage/name
        guard.owned(path, mode=0o400)
        is_text = name in (RESOURCES, SASS, PTXAS)
        raw = path.read_bytes() if is_text else None
        sha = _sha(raw) if is_text else down._digest(path)
        row = m['outputs'][key]
        need(isinstance(row, dict) and row.get('header_bytes', -1) is None and row.get('sha256') == sha,
             'changed static artifact')
        if is_text:
            text[name] = raw.decode('ascii')
        hashes[name] = sha
    kernels = _static(text[RESOURCES], text[SASS], text[PTXAS])
    host = oracle()
    return dict(screen=_screen(kernels), control=_launches(BLOCKS, BLOCKS), paired=_launches(2*BLOCKS),
                sm86=kernels, host_oracle=host, build_sha256=seal, object_sha256=hashes[OBJECT],
                image_sha256=hashes[CUBIN], stock_source_sha256=m['inputs'][str(STOCK)]['sha256'],
                paired_source_sha256=m['inputs'][str(KERNEL)]['sha256'])


def capture(source: Path) -> dict:
    """Consume an empty private issue-109 directory once; compile and inspect, never launch."""
    source = Path(source)
    guard.private(source, source.parent, ISSUE)
    need(next(source.iterdir(), None) is None, 'static capture needs an empty source directory')
    owner = Build(source, TRACK, ISSUE)
    dump, disasm = (down._tool(name) for name in ('cuobjdump', 'nvdisasm'))
    for path in (*INPUTS, dump, disasm, *(owner.cuda/name for name in (
            'bin/nvcc', 'bin/cudafe++', 'bin/ptxas', 'bin/fatbinary', 'nvvm/bin/cicc'))):
        owner.bind(path)
    stage = owner.stage
    obj = stage/OBJECT
    owner.compile([*owner.nvcc[:-4], '-Xptxas=-v'], KERNEL, obj)
    owner.call([dump, '--dump-resource-usage', '-arch', 'sm_86', obj], output=stage/RESOURCES)
    owner.call([dump, '-xelf', 'all', obj], cwd=stage)
    images = list(stage.glob('*.cubin'))
    need(len(images) == 1 and images[0].name.endswith('.sm_86.cubin'), 'missing or ambiguous SM86 image')
    image = stage/CUBIN
    images[0].rename(image)
    owner.call([disasm, '-c', '-ndf', image], output=stage/SASS)
    for name in (OBJECT, CUBIN, RESOURCES, SASS):
        (stage/name).chmod(0o400)
    owner.seal([stage/name for name in ARTIFACTS], study_protocol=PROTOCOL)
    return study(source)

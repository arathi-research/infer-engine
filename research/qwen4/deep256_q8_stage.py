"""Private SM86 T6 Q8_1 staging overlay and static per-CTA memory model."""

import struct
from textwrap import indent

_THREADS_ANCHOR = "namespace q8sm60 {\n\nconstexpr int THREADS = 256;\n"
_BEFORE = """template<int NCOLS, int TPR>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
"""
_STOCK = """    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {               // column j = b / nb, block b % nb
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
"""
_AFTER = "    __syncthreads();\n\n    constexpr int RPB = THREADS / TPR;\n"
_COOPERATIVE = r"""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    if constexpr (NCOLS == 6) {
        static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4 &&
                      offsetof(Q81Block, ds) == 0 && offsetof(Q81Block, qs) == 4);
        const int word_lane = int(threadIdx.x) % 8;
        for (int b = int(threadIdx.x) / 8; b < NCOLS * nb; b += THREADS / 8) {
            const Q81Block* xb = x + b;
            const auto from = __cvta_generic_to_global(xb->qs + 4 * word_lane);
            const auto to = static_cast<unsigned>(__cvta_generic_to_shared(
                sx + std::size_t(b) * 32 + 4 * word_lane));
            // One aligned word per lane, irrespective of how the stock copy is lowered.
            asm volatile("{\n\t"
                         ".reg .b32 word;\n\t"
                         "ld.global.b32 word, [%0];\n\t"
                         "st.shared.b32 [%1], word;\n\t"
                         "}" :: "l"(from), "r"(to) : "memory");
            if (word_lane == 0) sd[b] = __low2float(xb->ds);
        }
    } else
#endif
"""


def overlay(source: str) -> str:
    """Replace only the pinned staging context, retaining the stock loop for other cases."""
    context = _BEFORE + _STOCK + _AFTER
    if source.count(_THREADS_ANCHOR) != 1 or source.count(context) != 1:
        raise ValueError("unexpected Q8 staging context")
    stock = indent(_STOCK, '    ', lambda line: not line.startswith('#'))
    stage = _COOPERATIVE + "    {\n" + stock + "    }\n"
    return source.replace(context, _BEFORE + stage + _AFTER, 1)


_PHASES = tuple(range(0, 32, 4))
_STOCK_STORE_WIDTHS = (4, 8, 16)
_GUARD = b'\x9b' * 16
# Independent binary16 -> binary32 bit expectations for finite scale edge cases.
_SCALES = (
    (0x0000, 0x00000000), (0x8000, 0x80000000),
    (0x0001, 0x33800000), (0x8001, 0xb3800000),
    (0x7bff, 0x477fe000), (0xfbff, 0xc77fe000),
    (0x03ff, 0x387fc000), (0x83ff, 0xb87fc000),
    (0x0400, 0x38800000), (0x8400, 0xb8800000),
    (0x3c01, 0x3f802000), (0xc355, 0xc06aa000),
)


def _fixture(records):
    source, quants, scales = bytearray(), bytearray(), bytearray()
    for b in range(records):
        half, single = _SCALES[b % len(_SCALES)]
        payload = b'\x80\x7f\xff\x00\x01' + bytes((29*b + 13*i) % 256 for i in range(27))
        # The high half is not the scale. Vary it independently to catch using ds.y.
        source.extend(struct.pack('<HH', half, 0x5000 + b % 1024))
        source.extend(payload)
        quants.extend(payload)
        scales.extend(struct.pack('<I', single))
    quants.extend(scales)
    return source, quants


def _warps(records, lanes_per_record):
    step = 256 // lanes_per_record
    warp = 32 // lanes_per_record
    for base in range(0, records, step):
        end = min(base + step, records)
        for first in range(base, end, warp):
            yield range(first, min(first + warp, end))


def _moves(records, cooperative):
    """Yield the aligned (global byte, shared byte) pairs for each warp issue."""
    for warp in _warps(records, 8 if cooperative else 1):
        if cooperative:
            yield False, [(36*b + 4 + w, 32*b + w) for b in warp for w in range(0, 32, 4)]
        else:
            for w in range(0, 32, 4):
                yield False, [(36*b + 4 + w, 32*b + w) for b in warp]
        yield True, [(36*b, 32*records + 4*b) for b in warp]


def _arm(records, source, expected, cooperative):
    sector_counts = [0] * len(_PHASES)
    scale_rounds = quant_rounds = 0
    data_bytes = records * 32
    guard_bytes = len(_GUARD)
    shared = bytearray(len(expected) + 2 * guard_bytes)
    shared[:guard_bytes] = shared[-guard_bytes:] = _GUARD
    written = bytearray(len(expected) // 4)
    for scale, moves in _moves(records, cooperative):
        # Aligned words do not cross a sector; low-half (16-bit) and half2
        # (32-bit) loads at the scale address therefore have identical counts.
        for i, phase in enumerate(_PHASES):
            sector_counts[i] += len({(src + phase) // 32 for src, _ in moves})
        banks = [0] * 32
        for src, dst in moves:
            lo, hi = (data_bytes, len(expected)) if scale else (0, data_bytes)
            if (src % 4 or dst % 4 or not 0 <= src <= len(source) - 4 or
                    not lo <= dst <= hi - 4 or written[dst // 4]):
                raise AssertionError("unaligned, out-of-bounds, or duplicate staging word")
            # Prove source identity even for identical payload words in different records.
            if scale:
                required = 36 * ((dst - data_bytes) // 4)
            else:
                b, w = divmod(dst, 32)
                required = 36*b + 4 + w
            if src != required:
                raise AssertionError("misrouted staging word")
            value = (struct.pack('<f', struct.unpack_from('<e', source, src)[0])
                     if scale else source[src:src + 4])
            offset = guard_bytes + dst
            shared[offset:offset + 4] = value
            written[dst // 4] = 1
            banks[(dst // 4) % 32] += 1
        # Validated unique word addresses: no broadcast or overlapping stores.
        if scale:
            scale_rounds += max(banks)
        else:
            quant_rounds += max(banks)
    area = memoryview(shared)
    if (not all(written) or area[guard_bytes:-guard_bytes] != expected or
            area[:guard_bytes] != _GUARD or area[-guard_bytes:] != _GUARD):
        raise AssertionError("incomplete or inexact staging")
    # The stock quant words in one record use distinct banks. Each contiguous
    # vector store has the same bank multiplicity as one scalar store, with
    # fewer instructions (also true for 128B lane partitions, whose sizes are
    # multiples of the four-record bank period). Disassembly must establish
    # the actual widths and masks; these are not claims about compiler lowering.
    per_quant_issue = quant_rounds if cooperative else quant_rounds // 8
    shared_rounds = ({'4': quant_rounds + scale_rounds} if cooperative else
                     {str(width): (32 // width) * per_quant_issue + scale_rounds
                      for width in _STOCK_STORE_WIDTHS})
    return {"global_sectors": sector_counts, "shared_rounds": shared_rounds,
            "shared_quant_rounds_per_issue": per_quant_issue, "shared_scale_rounds": scale_rounds}


def model(k: int) -> dict:
    """Check both schedules byte-for-byte; report static counts per T6 CUDA block.

    global_sectors is indexed by the byte phase of the 4B-aligned input pointer
    within a 32B sector. The stock source loop assumes one scalar load per
    quant word (records guarantee only 4B alignment); verify this in SASS.
    shared_rounds is indexed by quant store width in bytes and includes scale
    stores. For mixed stock widths with identical lane masks, multiply the
    number of quant stores in the loop body by shared_quant_rounds_per_issue,
    then add shared_scale_rounds. The candidate issues one of each per warp
    iteration. Neither count represents physical transactions, cache misses,
    latency or throughput. Scheduling is independent of lanes per output row.
    """
    if type(k) is not int or k < 0 or k % 32:
        raise ValueError("K must be a nonnegative integer multiple of 32")
    records = 6 * (k // 32)
    source, expected = _fixture(records)
    return {"k": k, "records": records, "phases": list(_PHASES),
            "stock": _arm(records, source, expected, False),
            "candidate": _arm(records, source, expected, True),
            "proof": {"activation_bytes": 32*records, "scale_bytes": 4*records,
                      "guard_bytes": 2 * len(_GUARD), "finite_scale_cases": min(records, len(_SCALES))}}

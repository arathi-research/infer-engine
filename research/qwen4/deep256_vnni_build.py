"""Create a private Q4_K AVX-VNNI quant overlay, without changing installed sources.

The caller supplies the pinned compilation database and archives. No device, model
inputs, benchmark, or service is accessed by this module.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replace_once(text, old, new):
    require(text.count(old) == 1, 'source context changed: ' + old[:80])
    return text.replace(old, new, 1)


def section(text, start, end):
    require(text.count(start) == 1 and text.count(end) == 1, 'source section changed')
    a, b = text.index(start), text.index(end)
    require(a < b, 'source section order changed')
    return text[a:b]


def overlay(source):
    """Return a source-compatible overlay; stock implementations remain unchanged."""
    lanes = section(source, 'inline __m256i q4_K_lanes(', '// the fifth bit of sub-block J:')
    fused = lanes.replace('q4_K_lanes(', 'q4_K_lanes_vnni(', 1)
    fused = replace_once(fused,
        's0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * g), bcast16p(sc + 2 * g)));',
        's0 = _mm256_dpwssd_avx_epi32(s0, _mm256_maddubs_epi16(lo, ld256(aq + 64 * g)), bcast16p(sc + 2 * g));')
    fused = replace_once(fused,
        's1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * g + 32), bcast16p(sc + 2 * g + 1)));',
        's1 = _mm256_dpwssd_avx_epi32(s1, _mm256_maddubs_epi16(hi, ld256(aq + 64 * g + 32)), bcast16p(sc + 2 * g + 1));')
    fused = fused.replace('inline __m256i q4_K_lanes_vnni(', '__attribute__((target("avxvnni"), always_inline)) inline __m256i q4_K_lanes_vnni(', 1)
    source = replace_once(source, lanes, lanes + fused)
    block = section(source, 'inline void q4_K_block(', '}  // namespace d2_\n\nvoid dot_q4_K_q8_K_opt')
    candidate_block = block.replace('q4_K_block(', 'q4_K_block_vnni(', 1).replace('q4_K_lanes(', 'q4_K_lanes_vnni(')
    candidate_block = candidate_block.replace('inline void q4_K_block_vnni(', '__attribute__((target("avxvnni"), always_inline)) inline void q4_K_block_vnni(', 1)
    source = replace_once(source, block, block + candidate_block)
    kernels = section(source, 'void dot_q4_K_q8_K_opt(', 'void dot_q5_K_q8_K_opt(')
    candidate = kernels.replace('dot_q4_K_q8_K_opt(', 'dot_q4_K_q8_K_vnni(', 1).replace('dot_q4_K_q8_K_x4_avx2(', 'dot_q4_K_q8_K_x4_vnni(', 1).replace('q4_K_block(', 'q4_K_block_vnni(')
    candidate = candidate.replace('void dot_q4_K_q8_K_vnni(', '__attribute__((target("avxvnni"), noinline)) void dot_q4_K_q8_K_vnni(', 1)
    candidate = candidate.replace('void dot_q4_K_q8_K_x4_vnni(', '__attribute__((target("avxvnni"), noinline)) void dot_q4_K_q8_K_x4_vnni(', 1)
    source = replace_once(source, kernels, kernels + candidate)
    for name, counter in (('dot_q4_K_q8_K_opt', 'one'), ('dot_q4_K_q8_K_x4_avx2', 'four'),
                          ('dot_q4_K_q8_K_vnni', 'one'), ('dot_q4_K_q8_K_x4_vnni', 'four')):
        marker = name + '('
        start = source.index(marker)
        opening = source.index('{', start)
        source = source[:opening + 1] + '\n#ifdef DEEP256_VNNI_COUNTS\n    deep256_count_' + counter + '.fetch_add(1, std::memory_order_relaxed);\n#endif\n' + source[opening + 1:]
    source = replace_once(source, '#include "tier_common.hpp"', '''#include "tier_common.hpp"
#include "strata/quant/isa.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#ifdef DEEP256_VNNI_COUNTS
#include <atomic>
static std::atomic<unsigned long long> deep256_count_one{0}, deep256_count_four{0};
extern "C" void deep256_vnni_count_reset() { deep256_count_one.store(0); deep256_count_four.store(0); }
extern "C" unsigned long long deep256_vnni_count_one() { return deep256_count_one.load(); }
extern "C" unsigned long long deep256_vnni_count_four() { return deep256_count_four.load(); }
#endif''')
    old = 'DotTable avx2_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }\nDotX4Table avx2_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }'
    new = '''static bool q4_vnni_enabled() noexcept {
    const char* disabled = std::getenv("STRATA_NO_AVXVNNI");
    const char* forced = std::getenv("STRATA_FORCE_ISA");
    return caps().avx2 && caps().avx_vnni && !(disabled && std::atoi(disabled) != 0) &&
           !(forced && std::strcmp(forced, "avx2") == 0);
}
DotTable avx2_dot_table() noexcept {
    static const auto candidate = [] {
        std::array<DotKernel, sizeof kTable / sizeof kTable[0]> result{};
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = kTable[i];
            if (result[i].weight == Type::Q4_K && result[i].act == Type::Q8_K)
                result[i].fn = avx2::dot_q4_K_q8_K_vnni;
        }
        return result;
    }();
    return q4_vnni_enabled() ? DotTable{candidate.data(), (int)candidate.size()} : DotTable{kTable, (int)(sizeof kTable / sizeof kTable[0])};
}
DotX4Table avx2_dot_x4_table() noexcept {
    static const auto candidate = [] {
        std::array<DotX4Kernel, sizeof kX4Table / sizeof kX4Table[0]> result{};
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = kX4Table[i];
            if (result[i].weight == Type::Q4_K && result[i].act == Type::Q8_K)
                result[i].fn = avx2::dot_q4_K_q8_K_x4_vnni;
        }
        return result;
    }();
    return q4_vnni_enabled() ? DotX4Table{candidate.data(), (int)candidate.size()} : DotX4Table{kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])};
}'''
    return replace_once(source, old, new)


def parity_bytes(schedule, timing):
    """Exact probe output size for validated MIX1 widths and a probe mode."""
    require(type(timing) is bool and len(schedule) == 128, 'invalid schedule')
    require(all(1 <= len(row) <= 6 and
                all(type(width) is int and 1 <= width <= 6 for width in row) and sum(row) <= 48
                for row in schedule), 'invalid schedule')
    initial = (1 if timing else 96) * sum(range(1, 9)) * (512 + 2048) * 4
    primary = (sum(schedule[-1]) if timing else sum(map(sum, schedule))) * 2048 * 4
    pooled = 2 * 6 * sum(range(1, 9)) * 2048 * 4
    down = 2 * 2 * sum(range(1, 9)) * 2048 * 4
    return initial + primary + pooled + down


def parity_equal(reference, candidate, expected_bytes):
    """Compare separately-created parity outputs with an explicit expected size."""
    reference, candidate = Path(reference), Path(candidate)
    if expected_bytes <= 0 or reference.samefile(candidate):
        return False
    if reference.stat().st_size != expected_bytes or candidate.stat().st_size != expected_bytes:
        return False
    with reference.open('rb') as left, candidate.open('rb') as right:
        while True:
            a, b = left.read(1 << 20), right.read(1 << 20)
            if a != b:
                return False
            if not a:
                return True


def verify_archive(original, candidate, member, read_original, read_candidate, replacement):
    require(original == candidate, 'archive order changed')
    require(len(original) == len(set(original)) and original.count(member) == 1, 'ambiguous archive')
    for name in original:
        expected = replacement if name == member else read_original(name)
        require(read_candidate(name) == expected, 'archive member mismatch: ' + name)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(engine, build_dir, out):
    """Build only quant objects and archives, inside the study's device-hidden sandbox."""
    engine, build_dir, out = map(lambda p: Path(p).resolve(strict=True), (engine, build_dir, out))
    require(out.is_dir() and not any(out.iterdir()), 'output must be an empty directory')
    src = engine / 'src/quant/x86/dot_avx2.cpp'
    db = json.loads((build_dir / 'compile_commands.json').read_text())
    rows = [r for r in db if Path(r['file']) == src]
    require(len(rows) == 1 and Path(rows[0]['directory']) == build_dir, 'unexpected compiler record')
    row = rows[0]
    cc = shlex.split(row['command'])
    require(cc[0] == '/usr/bin/g++' and cc[-4:] == ['-o', row['output'], '-c', str(src)] and '-mavx2' in cc and not any('avx512' in x or 'avxvnni' in x for x in cc), 'unexpected compiler options')
    archive = build_dir / 'libstrata_quant.a'
    installed_obj = build_dir / row['output']
    member = installed_obj.name
    env = dict(PATH='/usr/bin:/bin', HOME=str(out), TMPDIR=str(out), LC_ALL='C', CUDA_VISIBLE_DEVICES='', CCACHE_DISABLE='1')
    def run(args):
        return subprocess.check_output(list(map(str, args)), cwd=build_dir, env=env)
    members = run(['ar', 't', archive]).decode().splitlines()
    require(members.count(member) == 1 and len(members) == len(set(members)), 'ambiguous archive')
    require(hashlib.sha256(run(['ar', 'p', archive, member])).hexdigest() == sha(installed_obj), 'installed archive object mismatch')
    stock = out / 'stock.o'
    run(cc[:-4] + ['-o', str(stock), '-c', str(src)])
    require(sha(stock) == sha(installed_obj), 'stock source does not reproduce object')
    candidate_src = out / 'dot_avx2.cpp'
    candidate_src.write_text(overlay(src.read_text()))
    candidate_obj = out / member
    # Relative includes in this translation unit resolve against its installed source directory.
    run(cc[:-4] + ['-iquote', str(src.parent), '-o', str(candidate_obj), '-c', str(candidate_src)])
    target = out / 'libstrata_quant.a'
    target.write_bytes(archive.read_bytes())
    run(['ar', 'r', target, candidate_obj])
    verify_archive(members, run(['ar', 't', target]).decode().splitlines(), member,
                   lambda name: run(['ar', 'p', archive, name]),
                   lambda name: run(['ar', 'p', target, name]), candidate_obj.read_bytes())
    counts_dir = out / 'counts'
    counts_dir.mkdir()
    counts_obj = counts_dir / member
    run(cc[:-4] + ['-DDEEP256_VNNI_COUNTS=1', '-iquote', str(src.parent), '-o', str(counts_obj), '-c', str(candidate_src)])
    counts_archive = counts_dir / 'libstrata_quant.a'
    counts_archive.write_bytes(archive.read_bytes())
    run(['ar', 'r', counts_archive, counts_obj])
    verify_archive(members, run(['ar', 't', counts_archive]).decode().splitlines(), member,
                   lambda name: run(['ar', 'p', archive, name]),
                   lambda name: run(['ar', 'p', counts_archive, name]), counts_obj.read_bytes())
    manifest = {'source': sha(src), 'stock_object': sha(stock), 'candidate_source': sha(candidate_src), 'candidate_object': sha(candidate_obj), 'stock_archive': sha(archive), 'candidate_archive': sha(target), 'counts_archive': sha(counts_archive), 'members': members}
    (out / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine', type=Path)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.engine, args.build_dir, args.out), sort_keys=True))


if __name__ == '__main__':
    main()

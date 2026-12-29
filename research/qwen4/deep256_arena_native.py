"""Audit the native arena decision without retaining log text or request contents."""
import re

import deep256_campaign_exposure as exposure
import deep256_campaign_placement as placement
from deep256_panel import Invalid, need

_GIB = 1 << 30
_PAYLOAD = 40 * 256 * 1703936
_NUMBER = r'[0-9]+\.[0-9]{2}'
_COMPLEMENT = re.compile(
    rf'FileExpertSource: mapped pinned cache complement ready: resident ({_NUMBER}) GiB, '
    rf'pinned ({_NUMBER}) GiB in [0-9]+ s; page-locked and mapped')
_LOADED = re.compile(rf'strata generate: loaded ({_NUMBER}) GiB at {_NUMBER} GiB/s')
_PLE = re.compile(r'strata generate: PLE table loaded \(not locked\) \(--ple-io ram\) in [0-9]+\.[0-9] s')


def _requests(text, lines, rows):
    need(isinstance(rows, list) and len(rows) >= 3 and all(isinstance(r, dict) for r in rows)
         and rows[0].get('name') == 'warm' and rows[-1].get('name') == 'tool'
         and all(isinstance(r.get('name'), str) and r['name'] and r['name'] not in ('warm', 'tool')
                 for r in rows[1:-1]), 'invalid native panel')
    summaries = list(exposure._summaries(text))
    need(len(summaries) == len(rows), 'incomplete native request evidence')
    offered_total = accepted_total = suffix_total = 0
    writer_offered = writer_accepted = writer_suffix = 0
    for index, (row, (counts, suffix)) in enumerate(zip(rows, summaries, strict=True)):
        prompt, reused, fresh, out, accepted, offered = counts
        native_row = row.get('native')
        need(isinstance(native_row, dict) and prompt == fresh > 0 and reused == 0 and out > 0
             and accepted <= min(offered, out)
             and exposure._matches(row, ('n', 'cached', 'out'), (prompt, reused, out))
             and exposure._matches(native_row, ('prompt_n', 'cache_n', 'predicted_n'),
                                   (fresh, reused, out)), 'request token count drift')
        if any(key in native_row for key in exposure._DRAFT_KEYS):
            need(exposure._matches(native_row, exposure._DRAFT_KEYS, (offered, accepted)),
                 'request draft count drift')
        else:
            need(offered == 0, 'missing request draft counts')
        suffix_offered = 0
        if suffix is not None:
            windows, suffix_accepted, suffix_offered = suffix
            need(0 < windows <= suffix_offered <= offered and
                 suffix_accepted <= min(suffix_offered, accepted) and
                 accepted - suffix_accepted <= offered - suffix_offered, 'invalid suffix counts')
            suffix_total += suffix_offered
        offered_total += offered
        accepted_total += accepted
        if 0 < index < len(rows) - 1:
            need(offered > 0, 'writer without draft offers')
            writer_offered += offered
            writer_accepted += accepted
            writer_suffix += suffix_offered
    need(0 < writer_suffix < writer_offered, 'missing stock writer draft exposure')
    position, seen = -1, False
    hits = lookups = offloaded = 0
    for line in lines:
        if exposure._PROMPT.fullmatch(line):
            need(position < 0 or seen, 'missing decode cache evidence')
            position += 1
            need(position < len(rows), 'extra native request')
            seen = False
        elif line.startswith('strata serve: decode expert cache hit rate'):
            need(position >= 0 and not seen, 'orphan or duplicate decode cache evidence')
            hit, lookup, off = placement.decode_counts(line)
            hits += hit
            lookups += lookup
            offloaded += off
            seen = True
    need(position == len(rows) - 1 and seen, 'incomplete decode cache evidence')
    return dict(offered=offered_total, accepted=accepted_total, suffix_offered=suffix_total,
                writer_offered=writer_offered, writer_accepted=writer_accepted,
                writer_suffix_offered=writer_suffix, hits=hits, lookups=lookups, offloaded=offloaded)


def native(text, rows, *, candidate: bool, explicit_slots=None):
    need(isinstance(text, str) and type(candidate) is bool, 'invalid native audit inputs')
    lines = [' '.join(line.split()) for line in text.splitlines()]
    result = _requests(text, lines, rows)
    reasons = []
    if result['offloaded']:
        reasons.append('expert offload observed')

    # Audit the stock placement with the unchanged strict parser.  A declined
    # prefill share or another native path is a mismatch, not a parsing error
    # that discards the independently reconciled request counters.
    try:
        profile = placement._profile(lines, gpu_misses=False, explicit_slots=explicit_slots)
        if profile['pool_workers'] != 13 or profile['experts'] != 10240:
            reasons.append('expert geometry or worker policy differs')
    except Invalid:
        profile = None
        reasons.append('stock placement policy not established')
    cache = [placement._CACHE.fullmatch(line) for line in lines
             if line.startswith('strata generate: expert cache ') and not line.startswith(placement._AUTO)]
    slots = int(cache[0][1]) if len(cache) == 1 and cache[0] else 0
    if not 0 < slots < 10240:
        reasons.append('expert cache capacity not established')
    if profile and profile['expert_slots'] != slots:
        reasons.append('expert cache capacity inconsistent')

    def exactly_one(prefix, pattern):
        found = [line for line in lines if line.startswith(prefix)]
        return len(found) == 1 and pattern.fullmatch(found[0]) is not None

    if not exactly_one('native dense: STRATA_Q8_INPLACE=', re.compile(
            r'native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place \([0-9.]+ MiB, \+0\.0 MiB VRAM\)')):
        reasons.append('packed native loader not established')
    if not exactly_one('strata generate: profile ', re.compile(
            r'strata generate: profile .+: 10240 ranked pairs, built for 10240 slots')):
        reasons.append('40 by 256 profile not established')
    if lines.count('strata: prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels.') != 1:
        reasons.append('40-layer native prompt path not established')
    if not exactly_one('strata generate: PLE table ', _PLE):
        reasons.append('unlocked RAM PLE policy not established')
    if not exactly_one('strata generate: PLE on, table ', re.compile(
            r'strata generate: PLE on, table 160003584 rows of .+')):
        reasons.append('native PLE table not established')

    share_declined = any(line.startswith('strata: the CPU prefill share is not armed by default:')
                         for line in lines)
    share_on = any(line.startswith('prefill: the CPU share is ON by default') for line in lines)
    if share_declined and share_on:
        reasons.append('contradictory prefill share evidence')
    share = 'declined' if share_declined else 'on' if share_on else 'unknown'
    pcie_refinement = any(line.startswith('strata serve: PCIe share:') for line in lines)
    # The arena may switch selectors mid-session without changing any CLI
    # switch. An armed probe is not evidence that the async tier ever ran.
    tier = [s for s in lines if s.startswith('strata serve: adaptive tier')]
    armed = any('blocking, and the asynchronous tier is tried' in s for s in tier)
    trying = any('trying the asynchronous tier for a while' in s for s in tier)
    kept = any('the asynchronous tier stays on' in s for s in tier)
    reverted = any('back to the blocking tier for this session' in s for s in tier)
    forced = any('adaptive tier asynchronous (--adapt-async 1)' in s for s in tier)
    if forced or (kept and reverted) or ((kept or reverted) and not trying) or (trying and not armed):
        reasons.append('unexpected adaptive selector policy')
    if not candidate and armed:
        reasons.append('unexpected adaptive probe on stock')
    result['adaptive'] = dict(auto_armed=armed, trial=trying, retained=kept, reverted=reverted,
                              forced=forced)

    complement_lines = [line for line in lines if line.startswith('FileExpertSource: ') and ' cache complement ready:' in line]
    complements = [_COMPLEMENT.fullmatch(line) for line in complement_lines]
    arena_lines = [line for line in lines if line.startswith('strata generate: expert arena:')]
    loaded_lines = [line for line in lines if line.startswith('strata generate: loaded ')]
    loaded = _LOADED.fullmatch(loaded_lines[0]) if len(loaded_lines) == 1 else None
    backing_bytes = 0
    pinned = False
    if candidate:
        if len(arena_lines) == 1:
            note = arena_lines[0].removeprefix('strata generate: expert arena: ')
            pinned = note.startswith('cudaHostRegister PORTABLE ok; ')
        if not pinned:
            reasons.append('whole arena registration not established')
        if loaded:
            backing_bytes = round(float(loaded[1]) * _GIB)
            if abs(backing_bytes - _PAYLOAD) > 0.0051 * _GIB:
                reasons.append('arena payload differs from pinned geometry')
        else:
            reasons.append('arena load size not established')
        if complement_lines or any(line.startswith(('strata generate: experts via mmap ',
                                                     'strata generate: resident RAM mode:')) for line in lines):
            reasons.append('arena source contradicts file or complement source')
    else:
        if len(complements) == 1 and complements[0] and complements[0][1] == complements[0][2] and float(complements[0][1]) > 0:
            backing_bytes = round(float(complements[0][1]) * _GIB)
            pinned = True
        else:
            reasons.append('mapped pinned stock complement not established')
        if arena_lines or loaded_lines:
            reasons.append('stock complement contradicts arena source')
        mmap_lines = [line for line in lines if line.startswith('strata generate: experts via mmap ')]
        if len(mmap_lines) != 1 or not mmap_lines[0].startswith('strata generate: experts via mmap (--mmap-experts;'):
            reasons.append('stock mapped source not established')
        resident = [line for line in lines if line.startswith('strata generate: resident RAM mode:')]
        mode = re.compile(r'strata generate: resident RAM mode: ([0-9]+\.[0-9]{2}) GiB of experts in RAM '
                          r'\(page-locked\), ([0-9]+) in the GPU cache; adaptive swaps exchange them with '
                          r'the GPU cache \(no file reads\)')
        witness = mode.fullmatch(resident[0]) if len(resident) == 1 else None
        if not witness or not complements or not complements[0] or witness[1] != complements[0][1] or int(witness[2]) != slots:
            reasons.append('stock resident mode not established')
    if any(line.startswith(('strata generate: not enough RAM for the expert arena',
                            'strata generate: WARNING: the whole resident RAM mode does not fit',
                            'strata generate: WARNING: the resident RAM mode does not fit',
                            'strata generate: WARNING: the RAM budget (')) for line in lines):
        reasons.append('backing admission or capacity fallback observed')
    result.update(expert_slots=slots, backing_bytes=backing_bytes, backing_bytes_rounded=True,
                  backing='arena' if candidate else 'complement', fully_pinned=pinned,
                  prefill_share=share, pcie_refinement_observed=pcie_refinement,
                  matched=not reasons, reasons=reasons)
    return result

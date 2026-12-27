"""Read the released coding capture; a caller cannot substitute another workload."""
from contextlib import contextmanager
import hashlib
import os

import deep256_campaign_capture as capture
import deep256_campaign_guard as guard
from deep256_panel import _json, need
import deep256_route_boundaries as boundaries


EVIDENCE = '866fd962ca957220694db8830cbab638b6d1c533045f4fed204e0037c5ae5401'
JOURNAL = '6fd10d9510961a053e08915d4895e5c6743265db8d7764f0b846bcfadb36a9ec'
NATIVE = '70ef31cfaee8fcaf23bf211cf9745855357ffe4434d0c5153a2bb244ae71561b'
PROFILE = '2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c'
PLAN = '594c6d5f95a99cae6b44e8b227c34fc9854511335fff996cb59cf0f17523f4f1'


@contextmanager
def source(run):
    """Validate the complete ledger, all writer boundaries and the raw byte identity."""
    from run_deep256_decision_replay import replay_campaign
    result = replay_campaign(run, EVIDENCE, JOURNAL)
    need(result['original_outcome'] == 'completed' and result['issue'] == 37 and result['plan_sha256'] == PLAN
         and result['capture']['placement']['expert_slots'] == 9400, 'not the original capture')
    arm = run/'comparison'/capture.ARM
    saved = _json((arm/'panel.json').read_bytes())
    receipt = _json((arm/'capture.json').read_bytes())
    need(receipt['panel_sha256'] == guard.digest(saved) and receipt['dump_sha256'] == NATIVE,
         'unmatched coding receipts')
    path = arm/capture.DUMP
    st = guard.owned(path, mode=0o400)
    with path.open('rb') as stream:
        need(st.st_size == receipt['dump_bytes'] and hashlib.file_digest(stream, 'sha256').hexdigest() == NATIVE,
             'changed native route image')
        stream.seek(0)
        boundaries._region(stream, len(boundaries._STARTUP), boundaries._STARTUP)
        boundaries._cut(stream, saved['route_offsets'][0])
        yield stream, saved, result['capture']
        after = os.fstat(stream.fileno())
        need(os.path.samestat(st, after) and st.st_size == after.st_size and st.st_ctime_ns == after.st_ctime_ns,
             'coding capture changed during replay')


def first_extras(stream):
    """First extra minimum-one dispatch per five-layer band, in physical routing order."""
    start = stream.tell()
    boundaries._region(stream, 3, (12, 12, 3))
    end = stream.tell()
    stream.seek(start)
    bands = {}
    while stream.tell() < end:
        parts = boundaries._line(stream).split()
        layer, misses = int(parts[0]), int(parts[3])
        if misses >= 2 and (misses * 38) >> 8 == 0 and layer // 5 not in bands:
            # The integer split takes the last `share` misses; minimum-one
            # takes just the last miss when the integer share is zero.
            expert = next(int(s.split(':')[0]) for s in reversed(parts[5:]) if s.endswith(':0'))
            bands[layer // 5] = (layer, expert)
    need(stream.tell() == end and len(bands) == 8, 'no matched sample in every layer band')
    return [bands[i] for i in range(8)]

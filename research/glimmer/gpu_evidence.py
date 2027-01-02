"""b13559 text-generation slot evidence, not client or kernel concurrency."""

import re
from collections import Counter


_COUNTS = ('prompt', 'initial', 'evaluated', 'generated', 'draft', 'accepted')
# Recognize records even when one side of the slot header has been damaged.
_MARKER = re.compile(r'launch_slot_|\bslot\s+(?:release|operator\(\)|print_timing)|\|\s*task\s+'
                     r'|processing task,|stop processing:|new prompt, n_ctx_slot|cached n_tokens'
                     r'|prompt eval time|draft acceptance')
_LINE = re.compile(
    r'\s*(\d{1,9})\.([0-5]\d)\.(\d{3})\.(\d{3})\s+([IW])\s+slot\s+'
    r'(\w+(?:\(\))?):\s+id\s+(\d{1,10})\s*\|\s*task\s+(-1|\d{1,10})\s*\|\s*(.+?)\s*\n', re.ASCII)
# Slot selection, initialization and checkpoint creation aren't task boundaries.
_AUXILIARY = ('load_model', 'select', 'select_donor', 'process_sing', 'start_waitin',
              'init_sampler', 'create_check', 'prompt_clear', 'prompt_save', 'cache_idle_s')
_PROMPT = re.compile(r'new prompt, n_ctx_slot = (\d+), n_keep = -?\d+, task\.n_tokens = (\d+)')
_CACHE = re.compile(r'cached n_tokens = (\d+), memory_seq_rm \[(\d+), end\)')
_TIME = re.compile(r'(prompt eval|eval|total) time = +(\d{1,15}\.\d{2}) ms / +(\d+) tokens'
                   r'( \( *\d+\.\d{2} ms per token, +\d+\.\d{2} tokens per second\))?')
_DRAFT = re.compile(r'draft acceptance = (\d\.\d{5}) \( *(\d+) accepted / +(\d+) generated\), mean len = +\d+\.\d{2}')
_STOP = re.compile(r'stop processing: n_tokens = (\d+), truncated = ([01])')


def _require(condition):
    if not condition:
        raise ValueError('inconsistent slot evidence')


def _prompt(row, level, detail):
    if level == 'W':
        # A complete hit is backed up one token for prompt logits, before the
        # first cache record. The original n_past is not the reused length.
        _require('prompt' in row and 'initial' not in row)
        n = row['prompt']
        _require(detail in (f'need to evaluate at least 1 token for each active slot (n_past = {n}, task.n_tokens() = {n})',
                            f'n_past was set to {n - 1}'))
        row['_full'] = True
    elif match := _PROMPT.fullmatch(detail):
        capacity, prompt = map(int, match.groups())
        _require('prompt' not in row and 0 < prompt <= capacity)
        row.update(prompt=prompt, capacity=capacity)
    elif match := _CACHE.fullmatch(detail):
        cached, pos = map(int, match.groups())
        _require('prompt' in row and 'evaluated' not in row and cached == pos
                 and row.get('_last', 0) <= cached < row['prompt'])
        if row.pop('_full', False):
            _require(cached == row['prompt'] - 1)
        # Later microbatches include work already done for THIS task.
        row.setdefault('initial', cached)
        row['_last'] = cached
    else:
        _require(detail.startswith(('restored context checkpoint (', 'erased invalidated context checkpoint (',
                                    'forcing full prompt re-processing due to lack of cache data (')))


def _timing(row, detail):
    if match := _TIME.fullmatch(detail):
        kind, ms, count, rates = match.groups()
        count, ms = int(count), float(ms)
        _require(count > 0 and bool(rates) == (kind != 'total'))
        if kind == 'prompt eval':
            _require('initial' in row and 'evaluated' not in row and row['initial'] + count == row['prompt'])
            row.update(evaluated=count, prompt_ms=ms)
        elif kind == 'eval':
            _require('evaluated' in row and 'generated' not in row)
            row.update(generated=count, eval_ms=ms)
        else:
            _require('generated' in row and 'total_ms' not in row and 'draft' not in row
                     and count == row['evaluated'] + row['generated']
                     and abs(ms - row['prompt_ms'] - row['eval_ms']) < 0.011)
            row['total_ms'] = ms
    elif match := _DRAFT.fullmatch(detail):
        ratio, accepted, draft = match.groups()
        accepted, draft = int(accepted), int(draft)
        _require('generated' in row and 'draft' not in row and 0 < draft and accepted <= draft
                 and abs(float(ratio) - accepted / draft) <= 0.0000051)
        row.update(draft=draft, accepted=accepted)
    elif detail.startswith('acc per pos = ('):
        _require('draft' in row)
    else:
        _require(detail.startswith(('prompt processing, n_tokens = ', 'n_gen = ', 'graphs reused = ', 'graph reallocs = ')))


def _release(row, detail, stamp):
    match = _STOP.fullmatch(detail)
    _require(match and 'generated' in row and stamp > row['_start'])
    final, truncated = map(int, match.groups())
    if 'draft' not in row:
        row.update(draft=0, accepted=0)
    # The last sampled token normally isn't in KV. Speculation commits the
    # verified batch before checking stop tokens, including a possible replay.
    extra = final - (row['prompt'] + row['generated'] - 1)
    _require(0 <= extra <= row['accepted'] + bool(row['draft']) and final <= row['capacity'])
    start = row.pop('_start')
    del row['_last']
    row.update(truncated=bool(truncated), final=final, launch_s=start / 1e6,
               release_s=stamp / 1e6, elapsed_s=(stamp - start) / 1e6)


def _parse(lines):
    tasks, active = {}, {}
    preamble = set()
    durations = Counter()
    last = 0
    for line in lines:
        if not _MARKER.search(line):
            continue
        event = _LINE.fullmatch(line)
        _require(event)
        minutes, seconds, ms, us, level, action, slot, task, detail = event.groups()
        if action in _AUXILIARY:
            _require(not _MARKER.search(detail))
            continue
        stamp = ((int(minutes) * 60 + int(seconds)) * 1000 + int(ms)) * 1000 + int(us)
        _require(stamp >= last and (level == 'I' or action == 'operator()'))
        # Half-open lifetimes: equal-stamp events cannot create a peak.
        if active and stamp > last:
            durations[len(active)] += stamp - last
        last = stamp
        slot, task = int(slot), int(task)
        if action == 'launch_slot_':
            _require(slot not in active)
            if task == -1:
                _require(detail == 'sampler params:' or detail.startswith('sampler chain: '))
                preamble.add(slot)
                continue
            _require(task not in tasks and re.fullmatch(r'processing task, is_child = [01]', detail))
            preamble.discard(slot)
            tasks[task] = active[slot] = dict(slot=slot, task=task, _start=stamp)
            continue
        row = active.get(slot)
        _require(row and row['task'] == task)
        if action == 'operator()':
            _prompt(row, level, detail)
        elif action == 'print_timing':
            _timing(row, detail)
        else:
            _require(action == 'release')
            _release(row, detail, stamp)
            del active[slot]
    _require(tasks and not active and not preamble)
    rows = list(tasks.values())
    return dict(complete=not any(row['truncated'] for row in rows), peak_active=max(durations),
                overlap_s=sum(us for n, us in durations.items() if n >= 2) / 1e6,
                active_s={str(n): us / 1e6 for n, us in durations.items()}, tasks=rows,
                totals={key: sum(row[key] for row in rows) for key in _COUNTS})


def summarize(path):
    """Snapshot one server.log; never attribute a partial prefix to a whole arm."""
    try:
        with path.open(encoding='utf-8', errors='replace') as lines:
            return _parse(lines)
    except (OSError, ValueError):
        return dict(complete=False, peak_active=0, overlap_s=0.0, active_s={}, tasks=[], totals={})

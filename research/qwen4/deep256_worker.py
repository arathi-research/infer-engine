"""Private epoch 31 inputs and observations. No host runtime or model imports."""
import hashlib
import os
from pathlib import Path
import stat

import deep256_panel as panel
from deep256_panel import digest, need
import deep256_replay as replay
from deep256_replay_fixture import PLAN_SHA256, ReplayFixture, SPLIT, TOTAL, VOCAB


ARMS = frozenset(replay._ORDER + replay.CUT_ORDER + replay.ROUTE_ORDER + replay.PROBE_ORDER)
ENV = 'STRATA_REPLAY31_DIR'


def _directory(path):
    info = path.lstat()
    need(path.resolve(strict=True) == path and stat.S_ISDIR(info.st_mode)
         and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700,
         'expected private worker directory')


def _read(path, mode=0o600):
    _directory(path.parent)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()
             and stat.S_IMODE(info.st_mode) == mode and 0 < info.st_size <= 2 << 20,
             'unsafe or incomplete worker receipt')
        data = stream.read(info.st_size + 1)
        need(len(data) == info.st_size, 'worker receipt changed')
        return data


def receipt(path, mode=0o400):
    result = panel._json(_read(path, mode))
    need(type(result) is dict, 'expected object receipt')
    return result


def prepare(directory: Path, arm: str, fixture: ReplayFixture, build: str, recipe: str, worker: str) -> None:
    _directory(directory)
    need(not any(directory.iterdir()) and arm in ARMS, 'expected a new private arm')
    ids = fixture.ids
    need(fixture.split == SPLIT and len(ids) == TOTAL
         and all(type(i) is int and 0 <= i < VOCAB for i in ids), 'invalid branch B extent')
    render = hashlib.sha256(fixture.render.encode()).hexdigest()
    prefix, suffix = digest(ids[:SPLIT]), digest(ids[SPLIT:])
    encoded = digest(ids)
    bound = digest(dict(plan=PLAN_SHA256, render=render, ids=encoded, split=SPLIT, prefix=prefix, suffix=suffix))
    need((render, encoded, prefix, suffix, bound) == (fixture.render_sha256, fixture.ids_sha256,
         fixture.prefix_sha256, fixture.suffix_sha256, fixture.fixture_sha256), 'branch B binding drift')
    fields = (worker, bound, build, recipe, render, encoded)
    need(all(map(replay._hash, fields)), 'invalid arm identity')
    fd = os.open(directory/'input.txt', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w', encoding='ascii') as out:
        out.write(' '.join(('replay31-v1', arm, *fields)) + '\n')
        out.write(' '.join(map(str, ids)) + '\n')


def input_sha(directory):
    return hashlib.sha256(_read(directory/'input.txt')).hexdigest()


def launch(effective, owner, cfg, binary, directory, prior):
    """The picker adds its solo cache budget. Do not mix implicit defaults between workers."""
    expected = [cfg['exe'], '--serve', *cfg['args'], '--conversation-cache-mib', '11264']
    env = {ENV: str(directory), 'STRATA_START_RETRIES': '0', 'STRATA_NO_PRESET': '1',
           'STRATA_KEEP_LEFTOVERS': '1', 'CUDA_VISIBLE_DEVICES': '0', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    pid = effective['pid']
    need(type(pid) is int and pid > 1 and cfg['extra_env'] == {ENV: str(directory)}
         and effective == dict(cmd=expected, env=env, pid=pid, sha256=binary), 'wrong effective worker')
    need(owner['invocation'] and owner['unit'] and owner['boot'] and owner['group'] and owner['inode'] > 0,
         'unbound worker generation')
    for previous in prior:
        need(previous['pid'] != pid and previous['owner']['boot'] == owner['boot']
             and all(previous['owner'][k] != owner[k] for k in ('unit', 'invocation', 'group')),
             'reused worker or boot drift')
    return dict(pid=pid, owner=owner, effective=digest(effective))


def released(mon, safety, samples, pid):
    """Require positive observations, not the monitor's initial sentinel minima."""
    mon.check()
    need(safety == dict(gpu_free_min_mib=mon.minimum, mem_available_min=mon.available,
                        peak_cgroup_bytes=mon.peak, paging_peak=mon.paging.peak, error=None)
         and mon.minimum >= 1536 and mon.available >= 8 << 30 and mon.peak > 0 and mon.paging.peak == 0,
         'unsafe replay worker')
    seen = False
    for row in samples:
        if 'pids' in row and (seen or row['pids']):
            need(row['pids'] == [pid] and [p['pid'] for p in row['cpu']] == [pid]
                 and row['cg']['inode'] == mon.owner['inode'], 'foreign or lost replay worker')
            seen = True
    need(seen, 'missing replay worker observations')


def transport(mon, key, body):
    # Native ERR becomes an SSE error event. Leave private_trial normally so
    # it can attest the end of that generation. Never retry a rejected stream.
    try:
        reply = mon.chat(key, body)
    except panel.Invalid:
        mon.check()
        return None
    return {k: reply[k] for k in ('model', 'usage', 'timings', 'finish')}


def observations(directory, arm, stream):
    """Read only after release. A rejected stream can substantiate only a direct native failure."""
    _directory(directory)
    names = {path.name for path in directory.iterdir()}
    expected = {'input.txt'}
    if arm in ('S1', 'R', 'S2'):
        expected.add('capture.bin')
    if 'difference.json' in names:
        need(arm == 'R' and stream is None and names == expected | {'difference.json'},
             'contradictory direct failure')
        return dict(difference=replay._difference(receipt(directory/'difference.json', 0o600)))

    need(arm in ARMS and stream is not None
         and names == expected | {'window.json', 'completion.json', 'suffix.sha256'},
         'missing or unexpected worker evidence')
    window = receipt(directory/'window.json', 0o600)
    completion = receipt(directory/'completion.json', 0o600)
    head = 'logits' if 'logits' in window else 'reduction'
    suffix = _read(directory/'suffix.sha256').decode('ascii')
    fields = {'emitted', 'finish'}
    if arm in replay.TAIL_ARMS:
        fields.add('route')
        replay.validate_route(completion, arm)
        if arm in replay.PROBES:
            fields.add('residuals')
    need(window.keys() == {'position', 'proposals', 'input', 'selected', head}
         and completion.keys() == fields
         and all(map(replay._hash, (suffix, window['input'], window[head]))), 'invalid native evidence')
    row = dict(window, **completion, suffix=suffix)
    replay._window(row, arm)
    # Strata counts the stop ID as a generated token before detokenization.
    counts = panel.native_counts(stream['usage'], stream['timings'])
    need(stream['model'] == panel.MODELS[1] and stream['finish'] == row['finish']
         and counts == (TOTAL, len(row['emitted']), 0), 'stream and worker disagree')
    return row

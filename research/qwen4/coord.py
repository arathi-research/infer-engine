#!/usr/bin/env python3
"""Atomic COORDINATION.json helper for multi-agent Qwen4 optimization."""
import datetime as dt
import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COORD_PATH = HERE / 'COORDINATION.json'
LOCK_PATH = HERE / '.coordination.lock'


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def default_state():
    return {
        'schema_version': 1,
        'updated_at': utcnow(),
        'invariants': {
            'gpu_lock': str(Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117/.next128-gpu-campaign.lock'),
            'switch_lock': str(Path.home() / 'app/infer-server/.engine-state.switch.lock'),
            'vram_floor_mib': 1536,
            'ram_floor_gib': 8,
            'fallback_arm': 'e4-t13-u256',
            'no_direct_dev_edits_during_phase1a': True,
        },
        'gpu_lane': {
            'owner': 'lane-1-gpu-worker',
            'state': 'idle',
            'active_arm': 'e4-t13-u256',
            'current_run_id': None,
            'updated_at': utcnow(),
        },
        'handoffs': {},
        'workers': {},
    }


def _read_locked():
    if not COORD_PATH.exists():
        return default_state()
    return json.loads(COORD_PATH.read_text(encoding='utf-8'))


def _write_locked(doc):
    doc['updated_at'] = utcnow()
    with tempfile.NamedTemporaryFile('w', dir=HERE, prefix='.coord.', delete=False, encoding='utf-8') as f:
        tmp = Path(f.name)
        try:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, COORD_PATH)


def update(mutator):
    os.umask(0o077)
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        doc = _read_locked()
        mutator(doc)
        _write_locked(doc)
        return doc
    finally:
        os.close(fd)


def set_gpu_state(state, active_arm=None, current_run_id=None, owner=None):
    def _m(doc):
        g = doc['gpu_lane']
        g['state'] = state
        if active_arm is not None:
            g['active_arm'] = active_arm
        if current_run_id is not None:
            g['current_run_id'] = current_run_id
        elif state == 'idle':
            g['current_run_id'] = None
        if owner is not None:
            g['owner'] = owner
        g['updated_at'] = utcnow()
    return update(_m)


def set_worker(worker_id, **fields):
    def _m(doc):
        w = doc['workers'].setdefault(worker_id, {})
        w.update(fields)
        w['updated_at'] = utcnow()
    return update(_m)


def set_handoff(name, **fields):
    def _m(doc):
        h = doc['handoffs'].setdefault(name, {})
        h.update(fields)
        h['updated_at'] = utcnow()
    return update(_m)


def get_gpu_state():
    try:
        return json.loads(COORD_PATH.read_text(encoding='utf-8'))['gpu_lane']['state']
    except Exception:
        return 'idle'


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'show'
    if cmd == 'init':
        doc = update(lambda d: None)
        print(json.dumps(doc, indent=2))
    elif cmd == 'show':
        print(json.dumps(_read_locked(), indent=2))
    elif cmd == 'gpu-state':
        print(get_gpu_state())
    elif cmd == 'set-gpu':
        state = sys.argv[2]
        arm = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
        run_id = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != '-' else None
        set_gpu_state(state, active_arm=arm, current_run_id=run_id)
    elif cmd == 'set-worker':
        wid = sys.argv[2]
        payload = json.loads(sys.argv[3])
        set_worker(wid, **payload)
    elif cmd == 'set-handoff':
        name = sys.argv[2]
        payload = json.loads(sys.argv[3])
        set_handoff(name, **payload)
    else:
        raise SystemExit(f'unknown command: {cmd}')

"""Read private epoch-31 logical captures, never a full host image at once."""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import re
import stat

from deep256_panel import Invalid, need
from deep256_repeat import first_difference
from deep256_replay import _EXTENTS, _QSA

_ARMS = ('S1', 'R', 'S2')
_MAIN = ('k', 'v', 'k_scale')
_DRAFT = ('draft_k', 'draft_v', 'draft_k_scale', 'draft_v_scale')
_INDEX = ('pooled', 'tail', 'dead', 'block_pos')


def _records():
    # Same model-layer and component precedence as replay31::compare. Each KV
    # record contains up to 256 whole cells, heads concatenated within a cell.
    draft, = _EXTENTS['draft_k'][0]
    for layer in (*range(draft + 1), -1):
        if layer == -1:
            components = ('ple',)
        elif layer == draft:
            components = _DRAFT
        elif layer in _QSA:
            components = _MAIN + _INDEX
        else:
            components = ('gdn', 'conv')
        for name in components:
            _, positions, width = _EXTENTS[name]
            if name in _MAIN or name in _DRAFT or name == 'pooled':
                for i in range(0, len(positions), 256):
                    yield name, layer, positions[i:i + 256], width
            else:
                yield name, layer, positions, width


def _private(root, name):
    def opener(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)

    return open(name, 'rb', opener=opener)


def _check_file(stream):
    info = os.fstat(stream.fileno())
    need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
         and stat.S_IMODE(info.st_mode) == 0o600, 'unsafe replay capture file')


@contextmanager
def _captures(dirs, arms, *, direct=False):
    with ExitStack() as stack:
        files, workers = {}, set()
        identity = None
        try:
            for arm in arms:
                need(arm in _ARMS and arm in dirs, 'missing replay capture arm')
                root = os.open(dirs[arm], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                stack.callback(os.close, root)
                info = os.fstat(root)
                need(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
                     'unsafe replay capture directory')
                if not direct:
                    try:
                        os.stat('difference.json', dir_fd=root, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        raise Invalid('native failure cannot complete a bracket')
                with _private(root, 'input.txt') as source:
                    _check_file(source)
                    header = source.readline(512)
                fields = header.split()
                need(header.endswith(b'\n') and len(fields) == 8 and fields[:2] == [b'replay31-v1', arm.encode()]
                     and all(re.fullmatch(b'[0-9a-f]{64}', word) for word in fields[2:]), 'invalid capture identity')
                worker = fields[2]
                if identity is None:
                    identity = fields[3:]
                need(worker not in workers and fields[3:] == identity, 'unmatched capture workers')
                workers.add(worker)
                stream = stack.enter_context(_private(root, 'capture.bin'))
                _check_file(stream)
                expected = b'replay31-state-v1 ' + arm.encode() + b' ' + worker + b'\n'
                need(stream.read(len(expected)) == expected, 'misbound replay capture')
                files[arm] = stream
            yield files
            need(all(not stream.read(1) for stream in files.values()), 'oversized replay capture')
        except OSError:
            raise Invalid('replay capture unavailable') from None


def _read(stream, size):
    check = stream.read(64)
    data = stream.read(size)
    need(len(data) == size and hashlib.sha256(data).hexdigest().encode() == check,
         'incomplete or corrupt replay capture')
    return data


def validate_capture(directory: Path, arm: str) -> str:
    """Validate a single admitted capture and hash its defined bytes, not its worker header."""
    digest = hashlib.sha256()
    with _captures({arm: directory}, (arm,), direct=True) as files:
        for _, _, positions, width in _records():
            digest.update(_read(files[arm], len(positions) * width))
    return digest.hexdigest()


def _compare(files, records):
    hashes = {arm: hashlib.sha256() for arm in _ARMS}
    differences = dict(capture=None, S1=None, S2=None)
    for name, layer, positions, width in records:
        size = len(positions) * width
        restored = _read(files['R'], size)
        hashes['R'].update(restored)
        for arm in ('S1', 'S2'):
            data = _read(files[arm], size)
            hashes[arm].update(data)
            if differences[arm] is None and data != restored:
                row, byte = divmod(first_difference(data, restored) - 1, width)
                differences[arm] = dict(component=name, layer=layer, position=positions[row], byte=byte)
    result = {arm: dict(capture=digest.hexdigest()) for arm, digest in hashes.items()}
    result['R'].update(restored=result['R']['capture'], differences=differences)
    return result


def split_observations(dirs: dict[str, Path]) -> dict[str, dict]:
    """Only after a successful bracket: native_split compared R to its own
    synchronized readback byte-for-byte before allowing generation to continue.
    The R capture is therefore also the exact logical stream for its readback.
    """
    with _captures(dirs, _ARMS) as files:
        return _compare(files, _records())

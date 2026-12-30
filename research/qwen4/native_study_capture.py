"""Descriptor-pinned private native prefill captures, sealed after drain."""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import stat

def _study_files():
    return {'output': ('output.jsonl', 4 << 20),
            'study': ('study.jsonl', 32 << 20),
            'logits': ('study.jsonl.logits', 5 * 248320 * 4)}


def _content_stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _stamp(st):
    return (*_content_stamp(st), st.st_ctime_ns, st.st_mode, st.st_uid, st.st_nlink)


def _file(directory, key, fd, modes, specs):
    name, limit = specs[key]
    st = os.fstat(fd)
    if (not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) not in modes or
            st.st_uid != os.getuid() or st.st_nlink != 1 or not 0 < st.st_size <= limit or
            (key == 'logits' and st.st_size != limit) or
            _stamp(st) != _stamp(os.stat(name, dir_fd=directory, follow_symlinks=False))):
        raise ValueError('invalid native study capture file')
    return st


def _check_folder(folder, fd):
    st = os.fstat(fd)
    if (st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) not in (0o700, 0o500) or
            folder.resolve(strict=True) != folder or not os.path.samestat(st, folder.lstat())):
        raise ValueError('invalid native study capture directory')


@contextmanager
def _opened(folder, modes, specs):
    folder = Path(folder).absolute()
    try:
        with ExitStack() as stack:
            directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, directory)
            _check_folder(folder, directory)
            files, inodes = {}, set()
            for key, (name, _) in specs.items():
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                stack.callback(os.close, fd)
                st = _file(directory, key, fd, modes, specs)
                inode = st.st_dev, st.st_ino
                if inode in inodes:
                    raise ValueError('duplicate native study capture file')
                inodes.add(inode)
                files[key] = fd, st
            yield directory, files
            _check_folder(folder, directory)
    except OSError:
        raise ValueError('native study capture unavailable') from None


def _unchanged(directory, key, fd, st, specs):
    if _stamp(_file(directory, key, fd, (stat.S_IMODE(st.st_mode),), specs)) != _stamp(st):
        raise ValueError('native study capture changed')


def _chunks(fd, size):
    while size:
        chunk = os.read(fd, min(size, 1 << 16))
        if not chunk:
            raise ValueError('truncated native study capture')
        size -= len(chunk)
        yield chunk


def _seal(folder, specs):
    seals = {}
    with _opened(folder, (0o600, 0o400), specs) as (directory, files):
        for key, (fd, st) in files.items():
            _unchanged(directory, key, fd, st, specs)
            if stat.S_IMODE(st.st_mode) != 0o400:
                os.fchmod(fd, 0o400)
                sealed = _file(directory, key, fd, (0o400,), specs)
                if _content_stamp(sealed) != _content_stamp(st):
                    raise ValueError('native study capture changed while sealing')
                files[key] = fd, sealed
            digest = hashlib.sha256()
            for chunk in _chunks(fd, st.st_size):
                digest.update(chunk)
            os.fsync(fd)
            seals[key] = digest.hexdigest()
        for key, (fd, st) in files.items():
            _unchanged(directory, key, fd, st, specs)
        os.fsync(directory)
    return seals


def _read(folder, seals, specs):
    if (type(seals) is not dict or seals.keys() != specs.keys() or
            any(type(value) is not str or len(value) != 64 or
                any(c not in '0123456789abcdef' for c in value) for value in seals.values())):
        raise ValueError('invalid native study capture seals')
    bundle = {}
    with _opened(folder, (0o400,), specs) as (directory, files):
        for key, (fd, st) in files.items():
            data = b''.join(_chunks(fd, st.st_size))
            if hashlib.sha256(data).hexdigest() != seals[key]:
                raise ValueError('native study capture seal mismatch')
            bundle[key] = data
        for key, (fd, st) in files.items():
            _unchanged(directory, key, fd, st, specs)
    return bundle


def seal(folder: Path) -> dict[str, str]:
    """Seal all three artifacts after successful worker exit and drain."""
    return _seal(folder, _study_files())


def read(folder: Path, seals: dict[str, str]) -> dict[str, bytes]:
    """Return only the sealed bytes from the same pinned capture files."""
    return _read(folder, seals, _study_files())

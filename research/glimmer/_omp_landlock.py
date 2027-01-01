"""Single-threaded launch stage: apply Landlock before execing bubblewrap."""

import ctypes
import os
import signal
import sys


# Linux x86-64 UAPI. The libc on the trial host need not expose Landlock wrappers.
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_NET_PORT = 2
_BIND_TCP, _CONNECT_TCP = 1, 2
_SET_PDEATHSIG, _SET_NO_NEW_PRIVS = 1, 38


def _checked(result):
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return result


def _restrict(port):
    if sys.platform != 'linux' or os.uname().machine != 'x86_64' or not 32768 <= port <= 65535:
        raise ValueError('requires Linux x86-64 and an ephemeral TCP port')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    _checked(libc.prctl(_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0))
    _checked(libc.prctl(_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
    if _checked(libc.syscall(_CREATE_RULESET, None, 0, _CREATE_RULESET_VERSION)) < 4:
        raise RuntimeError('Landlock ABI 4 or later required for TCP controls')
    # ABI 4 landlock_ruleset_attr: handled_access_fs, handled_access_net.
    rules = (ctypes.c_uint64 * 2)(0, _BIND_TCP | _CONNECT_TCP)
    fd = _checked(libc.syscall(_CREATE_RULESET, ctypes.byref(rules), ctypes.sizeof(rules), 0))
    try:
        # landlock_net_port_attr: allowed_access, port (host byte order).
        grant = (ctypes.c_uint64 * 2)(_CONNECT_TCP, port)
        _checked(libc.syscall(_ADD_RULE, fd, _RULE_NET_PORT, ctypes.byref(grant), 0))
        _checked(libc.syscall(_RESTRICT_SELF, fd, 0))
    finally:
        os.close(fd)


if __name__ == '__main__':
    _restrict(int(sys.argv[1]))
    os.execv('/usr/bin/bwrap', ['bwrap', *sys.argv[2:]])

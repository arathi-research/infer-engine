#!/usr/bin/env python3
"""Tiny TCP forwarder: listen on loopback, relay to a single upstream host:port.

Used so llama-server can bind Tailscale IPv4 only (LAN closed) while
127.0.0.1:PORT keeps working for local scripts and the context router.
"""

from __future__ import annotations

import argparse
import select
import socket
import sys
import threading


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _handle(client: socket.socket, upstream_host: str, upstream_port: int) -> None:
    upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        upstream.settimeout(30)
        upstream.connect((upstream_host, upstream_port))
        upstream.settimeout(None)
        client.settimeout(None)
        t1 = threading.Thread(target=_pipe, args=(client, upstream), daemon=True)
        t2 = threading.Thread(target=_pipe, args=(upstream, client), daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
    except OSError as exc:
        sys.stderr.write(f"loopback-forward: upstream error: {exc}\n")
    finally:
        try:
            client.close()
        except OSError:
            pass
        try:
            upstream.close()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, required=True)
    ap.add_argument("--to-host", required=True)
    ap.add_argument("--to-port", type=int, required=True)
    args = ap.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.listen_host, args.listen_port))
    srv.listen(128)
    sys.stderr.write(
        f"loopback-forward: {args.listen_host}:{args.listen_port} → "
        f"{args.to_host}:{args.to_port}\n"
    )
    sys.stderr.flush()

    try:
        while True:
            # Wake periodically so systemd stop is responsive if needed.
            readable, _, _ = select.select([srv], [], [], 1.0)
            if not readable:
                continue
            client, _addr = srv.accept()
            threading.Thread(
                target=_handle,
                args=(client, args.to_host, args.to_port),
                daemon=True,
            ).start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

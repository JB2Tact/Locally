"""Unit-test Python network blocker to prove zero Python-level network calls.

Note: Native libraries can bypass Python-level hooks; pair this guard with an OS-level
network trace (Windows WPR/netsh/ProcMon or macOS nettop/tcpdump) for live runs.
"""

from __future__ import annotations

import contextlib
import http.client
import socket
import urllib.request
from typing import Iterator


class NetworkAccessBlockedError(RuntimeError):
    """Raised when code attempts any Python network or socket operation."""


def _blocked_call(name: str):
    def _blocker(*args, **kwargs):
        raise NetworkAccessBlockedError(
            f"Forbidden Python network call attempted: {name}"
        )

    return _blocker


@contextlib.contextmanager
def block_python_network() -> Iterator[None]:
    """Monkeypatch stdlib socket/DNS/HTTP entry points to fail immediately on use."""
    orig_socket = socket.socket
    orig_create_connection = socket.create_connection
    orig_create_server = getattr(socket, "create_server", None)
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname
    orig_urlopen = urllib.request.urlopen
    orig_http_connect = http.client.HTTPConnection.connect
    orig_https_connect = http.client.HTTPSConnection.connect

    socket.socket = _blocked_call("socket.socket")  # type: ignore[assignment]
    socket.create_connection = _blocked_call("socket.create_connection")  # type: ignore[assignment]
    if orig_create_server is not None:
        socket.create_server = _blocked_call("socket.create_server")  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_call("socket.getaddrinfo")  # type: ignore[assignment]
    socket.gethostbyname = _blocked_call("socket.gethostbyname")  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_call("urllib.request.urlopen")  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _blocked_call("http.client.HTTPConnection.connect")  # type: ignore[assignment]
    http.client.HTTPSConnection.connect = _blocked_call("http.client.HTTPSConnection.connect")  # type: ignore[assignment]

    try:
        yield
    finally:
        socket.socket = orig_socket  # type: ignore[assignment]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]
        if orig_create_server is not None:
            socket.create_server = orig_create_server  # type: ignore[assignment]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.gethostbyname = orig_gethostbyname  # type: ignore[assignment]
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
        http.client.HTTPConnection.connect = orig_http_connect  # type: ignore[assignment]
        http.client.HTTPSConnection.connect = orig_https_connect  # type: ignore[assignment]

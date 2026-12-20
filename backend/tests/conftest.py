"""Shared fixtures. They keep every test offline and independent of the developer's machine."""

import socket
from collections.abc import Iterator
from typing import Any

import pytest

from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ignore the local ``.env`` file and any settings exported in the shell."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to look up a host name or open a connection."""

    def refuse_lookup(host: Any, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(f"Tests must run offline, but one tried to look up {host!r}")

    def refuse_connect(sock: socket.socket, address: Any) -> None:
        sock.close()
        raise RuntimeError(f"Tests must run offline, but one tried to connect to {address!r}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse_connect)

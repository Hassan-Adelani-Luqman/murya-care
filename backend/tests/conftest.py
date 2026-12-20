"""Shared fixtures. They keep every test offline and independent of the developer's machine."""

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.config import MANIFEST_PATH, Settings, get_settings
from app.schemas.corpus import Chunk, Manifest
from app.services.ingestion import load_manifest, main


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


@pytest.fixture(scope="session")
def manifest() -> Manifest:
    return load_manifest(MANIFEST_PATH)


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An index of the real excerpts, built with offline embeddings."""
    directory = tmp_path_factory.mktemp("index")
    assert main(["--mock", "--output", str(directory)]) == 0
    return directory


@pytest.fixture(scope="session")
def corpus(index_dir: Path) -> dict[str, Chunk]:
    """The indexed chunks, by ID."""
    lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return {chunk.chunk_id: chunk for chunk in map(Chunk.model_validate_json, lines)}

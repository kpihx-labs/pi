"""WS tests for the knowledge.ingest protocol event (Phase 23).

Uses a real uvicorn server + websockets client (the starlette TestClient WS
is broken with httpx — same decision as tests/test_ws.py).
"""

import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
import websockets

from o_engine.main import app

PORT = 8211


class _ServerThread(threading.Thread):
    """Runs uvicorn in a daemon thread until stopped."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self._server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="error"))

    def run(self) -> None:
        asyncio.run(self._server.serve())

    def stop(self) -> None:
        self._server.should_exit = True


@pytest.fixture(scope="module")
def server():
    """Start the engine once for this module."""
    thread = _ServerThread()
    thread.start()
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)
    yield
    thread.stop()


async def _connect() -> websockets.WebSocketClientProtocol:
    ws = await websockets.connect(f"ws://127.0.0.1:{PORT}/ws")
    json.loads(await ws.recv())  # session.start
    json.loads(await ws.recv())  # ir.snapshot
    return ws


def test_knowledge_ingest_narrates_and_reports_memory(server):
    """The vision's books: knowledge.ingest narrates and updates memory stats."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({
                "type": "knowledge.ingest",
                "knowledge": {"inode": "un inode stocke les métadonnées d'un fichier"},
            }))
            got_narration = False
            got_memory = False
            for _ in range(8):
                msg = json.loads(await ws.recv())
                if msg["type"] == "narration":
                    assert "J'ai ingéré" in msg["text"]
                    got_narration = True
                if msg["type"] == "memory":
                    assert msg["stats"]["nodes"] >= 1
                    got_memory = True
                if got_narration and got_memory:
                    break
            assert got_narration and got_memory

    asyncio.run(run())


def test_book_ingest_reads_and_narrates(server):
    """The child reads a real book: book.ingest narrates and grows memory."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({
                "type": "book.ingest",
                "text": "La convolution fait glisser un filtre sur une image. "
                        "Le filtre est une petite grille de poids. "
                        "Le résultat est une carte de caractéristiques.",
            }))
            got_narration = False
            got_memory = False
            for _ in range(8):
                msg = json.loads(await ws.recv())
                if msg["type"] == "narration":
                    assert "J'ai lu le livre" in msg["text"]
                    assert "fragments" in msg["text"]
                    got_narration = True
                if msg["type"] == "memory":
                    assert msg["stats"]["nodes"] >= 3
                    got_memory = True
                if got_narration and got_memory:
                    break
            assert got_narration and got_memory

    asyncio.run(run())


def test_book_ingest_rejects_empty(server):
    """book.ingest with empty text returns a structured error."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "book.ingest", "text": ""}))
            for _ in range(4):
                msg = json.loads(await ws.recv())
                if msg["type"] == "error":
                    assert "book.ingest needs a non-empty" in msg["error"]
                    return
            raise AssertionError("no error message received")

    asyncio.run(run())


def test_knowledge_ingest_rejects_empty(server):
    """knowledge.ingest with an empty dict returns a structured error."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "knowledge.ingest", "knowledge": {}}))
            for _ in range(4):
                msg = json.loads(await ws.recv())
                if msg["type"] == "error":
                    assert "knowledge.ingest needs a non-empty" in msg["error"]
                    return
            raise AssertionError("no error message received")

    asyncio.run(run())

"""End-to-end WebSocket tests against a real uvicorn server.

The engine is started in a background thread on an ephemeral port and driven
with the ``websockets`` client — a real network roundtrip, not a mocked
testclient.
"""

import asyncio
import json
import threading

import pytest
import uvicorn
import websockets

from o_engine.main import app

PORT = 8210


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
    """Start the engine once for the whole module."""
    thread = _ServerThread()
    thread.start()
    # Wait for the port to accept connections.
    for _ in range(50):
        try:
            import socket

            with socket.create_connection(("127.0.0.1", PORT), timeout=0.2):
                break
        except OSError:
            import time

            time.sleep(0.1)
    yield
    thread.stop()


async def _connect() -> websockets.WebSocketClientProtocol:
    ws = await websockets.connect(f"ws://127.0.0.1:{PORT}/ws")
    first = json.loads(await ws.recv())
    assert first["type"] == "session.start"
    second = json.loads(await ws.recv())
    assert second["type"] == "ir.snapshot"
    return ws


async def _until(ws, expected_type: str, rounds: int = 10):
    """Consume messages until one of the expected type arrives."""
    for _ in range(rounds):
        msg = json.loads(await ws.recv())
        if msg["type"] == expected_type:
            return msg
    raise AssertionError(f"no {expected_type} message received")


def test_health_endpoint(server):
    """The engine reports its health and mode."""
    import httpx

    resp = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] in ("llm", "deterministic")
    assert "memory" in body


def test_ws_handshake(server):
    """The session starts with the canonical snapshot."""

    async def run():
        async with await _connect() as ws:
            tick = json.loads(await ws.recv())
            assert tick["type"] == "conscious.tick"
            assert "field" in tick and "memory" in tick

    asyncio.run(run())


def test_ws_voice_roundtrip(server):
    """A voice final triggers narration + snapshot + consciousness report."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "voice.final", "text": "explique moi ce qu'est un inode"}))
            types = set()
            report = None
            for _ in range(15):
                msg = json.loads(await ws.recv())
                types.add(msg["type"])
                if msg["type"] == "consciousness.report":
                    report = msg
                    break
            assert "narration" in types or "ir.snapshot" in types
            assert report is not None and report["aware"] is True

    asyncio.run(run())


def test_ws_seal_cycle(server):
    """Seal gesture -> sealed phase; unseal -> live phase."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "seal.gesture", "bounds": {"x": 0, "y": 0, "w": 300, "h": 200}}))
            phase_msg = await _until(ws, "phase")
            assert phase_msg["value"] == "sealed"
            await ws.send(json.dumps({"type": "unseal"}))
            unseal_msg = await _until(ws, "phase")
            assert unseal_msg["value"] == "live"

    asyncio.run(run())


def test_ws_ping_pong(server):
    """Ping is answered with pong."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "ping"}))
            msg = await _until(ws, "pong")
            assert "t_ms" in msg

    asyncio.run(run())


def test_ws_unknown_type_reports_error(server):
    """Unknown message types return a structured error."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "nonsense"}))
            msg = await _until(ws, "error")
            assert "nonsense" in msg["error"]

    asyncio.run(run())

"""WS tests for graded partial edits (Phase 24): entity.move / entity.relabel.

The vision: "je peux le couper, faire des ajustements avec mon style, il les
voit, ajuste ses explications visuelles." These tests prove the human's
hand-adjustments travel the protocol and the engine responds (audit +
narration).

Uses a real uvicorn server + websockets client (starlette TestClient WS is
broken with httpx — same decision as test_ws.py / test_knowledge_ws.py).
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

PORT = 8212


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


async def _until(ws, expected_type: str, rounds: int = 10):
    """Consume messages until one of the expected type arrives."""
    for _ in range(rounds):
        msg = json.loads(await ws.recv())
        if msg["type"] == expected_type:
            return msg
    raise AssertionError(f"no {expected_type} message received")


def _first_box(ir):
    return next(e for e in ir["semantic"]["entities"] if e["kind"] == "box")


def test_entity_move_applies_and_narrates(server):
    """entity.move moves the box and the engine narrates the audit."""

    async def run():
        async with await _connect() as ws:
            # Draw a seed so there is a box to move.
            await ws.send(json.dumps({"type": "voice.final", "text": "dessine un schéma"}))
            ir_msg = await _until(ws, "ir.snapshot", 15)
            box = _first_box(ir_msg["ir"])
            old = box["bounds"]["x"]
            # The human moves the box by hand.
            await ws.send(json.dumps({
                "type": "entity.move",
                "entity_id": box["id"],
                "bounds": {**box["bounds"], "x": old + 50},
            }))
            narration = await _until(ws, "narration")
            assert "déplacé" in narration["text"]
            new_ir = await _until(ws, "ir.snapshot")
            moved = next(e for e in new_ir["ir"]["semantic"]["entities"] if e["id"] == box["id"])
            assert moved["bounds"]["x"] == old + 50

    asyncio.run(run())


def test_entity_relabel_applies_and_narrates(server):
    """entity.relabel re-labels the box and the engine narrates."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({"type": "voice.final", "text": "dessine un schéma"}))
            ir_msg = await _until(ws, "ir.snapshot", 15)
            box = _first_box(ir_msg["ir"])
            await ws.send(json.dumps({
                "type": "entity.relabel",
                "entity_id": box["id"],
                "text": "mon idée",
            }))
            narration = await _until(ws, "narration")
            assert "renommé" in narration["text"]
            new_ir = await _until(ws, "ir.snapshot")
            relabeled = next(e for e in new_ir["ir"]["semantic"]["entities"] if e["id"] == box["id"])
            assert relabeled["text"] == "mon idée"

    asyncio.run(run())


def test_entity_move_unknown_id_errors(server):
    """entity.move on an unknown entity returns a structured error."""

    async def run():
        async with await _connect() as ws:
            await ws.send(json.dumps({
                "type": "entity.move",
                "entity_id": "ent_does_not_exist",
                "bounds": {"x": 0, "y": 0, "w": 10, "h": 10},
            }))
            msg = await _until(ws, "error")
            assert "does not exist" in msg["error"]

    asyncio.run(run())

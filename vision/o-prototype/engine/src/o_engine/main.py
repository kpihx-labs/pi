"""O engine — FastAPI + WebSocket runtime.

Wire protocol (see ``docs/CONTRACT.md``):

- Client -> server: ``ping``, ``stroke.end``, ``seal.gesture``, ``voice.final``,
  ``unseal``, ``ir.get``.
- Server -> client: ``session.start``, ``ir.snapshot``, ``phase``,
  ``narration`` (spoken), ``consciousness.report``, ``projection.ready``,
  ``pong``.

The engine owns one Session (IR + SealGate + Tools + Agent + Conscious) shared
by all connected clients — O is a singular colloquium: you and the agent on the
same sheet.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .agent import Agent
from .conscious.cortex import Cortices
from .conscious.field import ConsciousField
from .conscious.graph import MemoryGraph
from .conscious.sleep import Consolidator
from .ir import IR
from .llm import LLMAdapter
from .seal import SealGate
from .tools import ToolRegistry, register_defaults
from .witness import Witness

app = FastAPI(title="O Engine", version="0.1.0")

PROJECTOR_ROOT = os.environ.get("O_PROJECTOR_ROOT", os.path.expanduser("~"))


def _build_session() -> dict[str, Any]:
    """Assemble one O session: all modules wired together."""
    ir = IR(language="fr")
    gate = SealGate()
    tools = ToolRegistry(gate, root=PROJECTOR_ROOT)
    register_defaults(tools)
    memory = MemoryGraph()
    field = ConsciousField(size=24)
    cortices = Cortices(size=12)
    agent = Agent(
        ir=ir,
        gate=gate,
        tools=tools,
        llm=LLMAdapter(),
        memory=memory,
        field=field,
        consolidator=Consolidator(),
        witness=Witness(),
    )
    return {"ir": ir, "gate": gate, "tools": tools, "agent": agent, "cortices": cortices}


SESSION = _build_session()


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness probe."""
    llm = SESSION["agent"].llm
    return {
        "status": "ok",
        "service": "o-engine",
        "version": "0.1.0",
        "mode": "llm" if llm.available else "deterministic",
        "memory": SESSION["agent"].memory.stats(),
    }


@app.get("/config")
async def config() -> dict[str, Any]:
    """Runtime configuration for the surface."""
    return {
        "engine_mode": "llm" if SESSION["agent"].llm.available else "deterministic",
        "projector_root": PROJECTOR_ROOT,
        "ws_path": "/ws",
    }


async def _send(ws: WebSocket, message: dict[str, Any]) -> None:
    """Send one JSON message over the socket."""
    await ws.send_text(json.dumps(message, ensure_ascii=False))


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    """The single WebSocket endpoint: the shared plane."""

    await ws.accept()
    ir: IR = SESSION["ir"]
    agent: Agent = SESSION["agent"]
    gate: SealGate = SESSION["gate"]
    cortices: Cortices = SESSION["cortices"]

    await _send(ws, {
        "type": "session.start",
        "session_id": ir.session_id,
        "schema_version": "schematic.ir.v1",
        "phase": ir.phase,
    })
    await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})

    # Conscious heartbeat: the field stays alive even in silence.
    running = True

    async def conscious_loop() -> None:
        while running:
            try:
                await asyncio.sleep(2.0)
                cortices.dream(energy=0.01)
                cortices.integrate()
                cortices.step(alpha=0.08)
                agent.field.step(alpha=0.08)
                await _send(ws, {
                    "type": "conscious.tick",
                    "field": agent.field.render(),
                    "cortices": cortices.integrate_probe(),
                    "memory": agent.memory.stats(),
                })
            except Exception:  # noqa: BLE001 — socket may be closed
                return

    loop_task = asyncio.create_task(conscious_loop())

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await _send(ws, {"type": "error", "error": "invalid json"})
                continue
            mtype = msg.get("type")

            if mtype == "ping":
                await _send(ws, {"type": "pong", "t_ms": __import__("time").time() * 1000})

            elif mtype == "voice.final":
                text = str(msg.get("text", "")).strip()
                if not text:
                    continue
                ir.set_orb(state="listening", intensity=0.8, attention=1.0)
                result = agent.handle_voice(text)
                # Reply with narration (spoken by the surface TTS).
                if result["spoke"]:
                    ir.add_utterance(role="agent", text=result["spoke"])
                    await _send(ws, {"type": "narration", "text": result["spoke"], "speak": True})
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                await _send(ws, {"type": "consciousness.report", **result["report"]})

            elif mtype == "stroke.end":
                result = agent.handle_stroke(
                    msg.get("stroke_id", "st_client"),
                    msg.get("points", []),
                    msg.get("width", 3.0),
                )
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                if result["report"]:
                    await _send(ws, {"type": "consciousness.report", **result["report"]})

            elif mtype == "seal.gesture":
                bounds = msg.get("bounds", {})
                if gate.phase == "sealed":
                    await _send(ws, {"type": "phase", "value": "sealed", "error": "already sealed"})
                else:
                    result = agent.handle_seal(bounds)
                    await _send(ws, {"type": "phase", "value": "sealed", "seal": result["seal"]})
                    await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                    narration = "Le cercle est scellé. Les outils d'écriture sont maintenant disponibles dans ce périmètre."
                    ir.add_utterance(role="agent", text=narration)
                    await _send(ws, {"type": "narration", "text": narration, "speak": True})

            elif mtype == "unseal":
                result = agent.handle_unseal()
                await _send(ws, {"type": "phase", "value": "live"})
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                narration = "Le sceau est levé. Nous sommes de retour en phase live."
                ir.add_utterance(role="agent", text=narration)
                await _send(ws, {"type": "narration", "text": narration, "speak": True})

            elif mtype == "knowledge.ingest":
                # The vision's "books": give the agent things to ingest.
                # knowledge = {"label": "content text", ...}
                knowledge = msg.get("knowledge", {})
                if not isinstance(knowledge, dict) or not knowledge:
                    await _send(ws, {"type": "error", "error": "knowledge.ingest needs a non-empty knowledge dict"})
                    continue
                n = agent.ingest_knowledge(knowledge)
                narration = f"J'ai ingéré {n} concepts dans ma mémoire vivante."
                ir.add_utterance(role="agent", text=narration)
                await _send(ws, {"type": "narration", "text": narration, "speak": True})
                await _send(ws, {"type": "memory", "stats": agent.memory.stats()})

            elif mtype == "book.ingest":
                # The vision's child reads a REAL book (Phase 30): the raw
                # text is segmented and ingested into the living memory.
                book_text = str(msg.get("text", "")).strip()
                if not book_text:
                    await _send(ws, {"type": "error", "error": "book.ingest needs a non-empty text"})
                    continue
                n = agent.ingest_book(book_text)
                narration = f"J'ai lu le livre et j'ai retenu {n} fragments dans ma mémoire vivante."
                ir.add_utterance(role="agent", text=narration)
                await _send(ws, {"type": "narration", "text": narration, "speak": True})
                await _send(ws, {"type": "memory", "stats": agent.memory.stats()})

            elif mtype == "ir.get":
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})

            elif mtype == "entity.move":
                # The vision: "je peux le couper, faire des ajustements avec
                # mon style" — the human moves a box by hand; the engine
                # applies it, audits the plane, and narrates.
                entity_id = str(msg.get("entity_id", ""))
                bounds = msg.get("bounds")
                if not entity_id or not isinstance(bounds, dict):
                    await _send(ws, {"type": "error", "error": "entity.move needs entity_id and bounds"})
                    continue
                try:
                    ir.update_entity(entity_id, bounds=bounds)
                except ValueError as exc:
                    await _send(ws, {"type": "error", "error": str(exc)})
                    continue
                report = agent.witness.inspect(ir).to_dict()
                narration = f"J'ai déplacé {entity_id} là où tu l'as mis. Le score de qualité visuelle est de {report['score']:.2f}."
                ir.add_utterance(role="human", text=f"[move] {entity_id}")
                await _send(ws, {"type": "narration", "text": narration, "speak": True})
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                await _send(ws, {"type": "consciousness.report", **report})

            elif mtype == "entity.relabel":
                # The vision: "faire des ajustements avec mon style" — the
                # human re-labels a box; the engine applies it, re-audits
                # the semantics (Phase 22 witness), and narrates.
                entity_id = str(msg.get("entity_id", ""))
                text = str(msg.get("text", "")).strip()
                if not entity_id or not text:
                    await _send(ws, {"type": "error", "error": "entity.relabel needs entity_id and text"})
                    continue
                try:
                    ir.update_entity(entity_id, text=text)
                except ValueError as exc:
                    await _send(ws, {"type": "error", "error": str(exc)})
                    continue
                report = agent.witness.inspect(ir).to_dict()
                unknown = agent.semantic_witness()
                narration = f"J'ai renommé {entity_id} en « {text[:30]} »."
                if unknown:
                    narration += " Mais certaines relations ne correspondent plus à ma mémoire : " + ", ".join(unknown) + "."
                ir.add_utterance(role="human", text=f"[relabel] {entity_id} -> {text}")
                await _send(ws, {"type": "narration", "text": narration, "speak": True})
                await _send(ws, {"type": "ir.snapshot", "ir": ir.snapshot()})
                await _send(ws, {"type": "consciousness.report", **report})

            else:
                await _send(ws, {"type": "error", "error": f"unknown message type: {mtype}"})
    except WebSocketDisconnect:
        pass
    finally:
        running = False
        loop_task.cancel()

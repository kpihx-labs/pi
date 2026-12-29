"""Tests for the engine's "youtube live" — the research loop wired in.

Phase 20 of the O research program: ingest knowledge (the vision's "books"),
evoke from the living memory (P16), draw symbolic tokens with a per-token
witness audit (P19), and narrate — the science becomes the living protocol.
"""

from o_engine.agent import Agent
from o_engine.ir import IR
from o_engine.seal import SealGate
from o_engine.tools import ToolRegistry, register_defaults

KNOWLEDGE = {
    "inode": "un inode stocke les métadonnées d'un fichier",
    "métadonnées": "les métadonnées décrivent le fichier : taille, permissions, dates",
    "blocs": "les blocs de données contiennent le contenu du fichier",
    "permissions": "les permissions rwx contrôlent qui peut lire écrire exécuter",
    "fichier": "un fichier est un flux d'octets nommé dans le système",
    "laplacien": "le laplacien diffuse chaque point vers la moyenne de ses voisins",
    "diffusion": "la diffusion lisse le champ, les détails s'estompent",
    "convolution": "le noyau de convolution détecte des motifs locaux dans une image",
    "filtre": "un filtre extrait une caractéristique de l'image",
    "pooling": "le pooling réduit la dimension de la carte de caractéristiques",
    "gradient": "la descente de gradient converge vers un minimum",
    "réseau": "le réseau de neurones propage l'erreur en arrière",
}


def _agent() -> Agent:
    ir = IR()
    gate = SealGate()
    tools = ToolRegistry(gate, root="/tmp")
    register_defaults(tools)
    return Agent(ir=ir, gate=gate, tools=tools)


def test_ingest_knowledge():
    """The vision's books: concepts are ingested into the living memory."""
    agent = _agent()
    n = agent.ingest_knowledge(KNOWLEDGE)
    assert n == len(KNOWLEDGE)
    assert agent.memory.stats()["nodes"] == len(KNOWLEDGE)


def test_evoke_from_memory():
    """The agent evokes what it knows — the analogies are in the graph."""
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    hits = agent.memory.evoke("explique-moi ce qu'est un inode", top_k=3)
    assert hits
    assert any("inode" in h.text for h in hits)


def test_draw_evoked_draws_boxes_and_arrows():
    """The evoked drawing places red boxes + arrows on the plane."""
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    drew = agent._draw_evoked("explique-moi inode")
    assert len(drew) >= 2  # root + at least one neighbor
    assert all(e["ink"] == "red" for e in drew)
    assert any(r["ink"] == "red" for r in agent.ir.relations)


def test_draw_evoked_per_token_witness():
    """Per-token audit: after drawing, the witness reports a clean plane.

    The schematic is looked at after every token (Phase 19); the delivery
    only happens after a clean second look (O.md). The witness score of the
    final schematic must be 1.0 (no residual defects).
    """
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    agent._draw_evoked("explique-moi inode")
    report = agent.witness.inspect(agent.ir)
    assert report.score == 1.0
    assert report.aware is True


def test_handle_voice_uses_evoked_drawing():
    """A voice request to explain a known concept draws it (not just speaks)."""
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    outcome = agent.handle_voice("explique-moi ce qu'est un inode")
    red_boxes = [e for e in agent.ir.entities if e["ink"] == "red" and e["kind"] == "box"]
    assert len(red_boxes) >= 2
    assert outcome["spoke"]
    assert outcome["report"]["aware"] is True


def test_semantic_witness_sees_unknown_relation():
    """The semantic witness (P22) flags relations the memory does not know.

    A relation inode -> permissions that was never learned must be reported
    by the semantic audit, even though the spatial witness is blind to it.
    """
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    a = agent.ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 10, "h": 10}, text="inode : un inode")
    b = agent.ir.add_entity("box", "red", {"x": 200, "y": 0, "w": 10, "h": 10}, text="permissions : rwx")
    agent.ir.add_relation(a["id"], b["id"], ink="red")
    issues = agent.semantic_witness()
    assert any("inode -> permissions" in i for i in issues)


def test_semantic_witness_clean_when_known():
    """Known relations (inode -> métadonnées) pass the semantic audit."""
    agent = _agent()
    agent.ingest_knowledge(KNOWLEDGE)
    a = agent.ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 10, "h": 10}, text="inode : un inode")
    b = agent.ir.add_entity("box", "red", {"x": 200, "y": 0, "w": 10, "h": 10}, text="métadonnées : les métadonnées décrivent le fichier")
    agent.ir.add_relation(a["id"], b["id"], ink="red")
    assert agent.semantic_witness() == []


def test_blue_stroke_seeds_the_field():
    """The human's blue ink enters the living memory (Phase 27).

    A blue stroke must leave a grain in the memory field (energy grows),
    exactly like the agent's red draws — the human is a participant, not
    an observer.
    """
    agent = _agent()
    e0 = float(agent.field.render()["energy"])
    agent.handle_stroke(
        "st_blue_test",
        [{"x": 5, "y": 5}, {"x": 6, "y": 6}, {"x": 7, "y": 7}],
        width=3.0,
    )
    e1 = float(agent.field.render()["energy"])
    assert e1 > e0, f"the blue stroke left no trace in the field ({e0} -> {e1})"
    # and the gesture entered the memory graph too
    assert agent.memory.stats()["nodes"] >= 1


def test_voice_seeds_the_field():
    """The human's voice seeds the field (Phase 28) — every action traces."""
    agent = _agent()
    e0 = float(agent.field.render()["energy"])
    agent.handle_voice("explique-moi ce qu'est un inode")
    e1 = float(agent.field.render()["energy"])
    assert e1 > e0, f"the voice left no trace in the field ({e0} -> {e1})"


def test_seal_seeds_the_field():
    """The seal gesture seeds the field too (Phase 28)."""
    agent = _agent()
    e0 = float(agent.field.render()["energy"])
    agent.handle_seal({"x": 0, "y": 0, "w": 200, "h": 150})
    e1 = float(agent.field.render()["energy"])
    assert e1 > e0, f"the seal left no trace in the field ({e0} -> {e1})"


def test_draw_evoked_empty_memory_returns_nothing():
    """Without ingested knowledge, the evoked drawing is a no-op (no crash)."""
    agent = _agent()
    drew = agent._draw_evoked("explique-moi inode")
    assert drew == []

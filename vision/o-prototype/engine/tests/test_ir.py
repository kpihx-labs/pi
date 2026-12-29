"""Tests for the Schematic IR runtime (layer 1: session, layer 2: semantic)."""

import pytest

from o_engine.ir import IR


def test_session_layers_present():
    """A fresh IR exposes the four layers in its snapshot."""
    ir = IR(session_id="sess_test", language="fr")
    snap = ir.snapshot()
    assert snap["schema_version"] == "schematic.ir.v1"
    assert snap["session"]["session_id"] == "sess_test"
    assert snap["session"]["phase"] == "live"
    assert set(snap["semantic"]) == {"entities", "relations"}
    assert set(snap["discursive"]) == {"utterances", "focus"}
    assert "motor" in snap


def test_add_entity_blue_and_red():
    """Blue (human) and red (agent) entities coexist with distinct ids."""
    ir = IR()
    blue = ir.add_entity("box", "blue", {"x": 0, "y": 0, "w": 10, "h": 10})
    red = ir.add_entity("box", "red", {"x": 5, "y": 5, "w": 10, "h": 10})
    assert blue["id"].startswith("ent_")
    assert red["id"].startswith("ag_")
    assert blue["ink"] == "blue" and red["ink"] == "red"


def test_invalid_ink_rejected():
    """Inks are never mixed: unknown ink raises."""
    ir = IR()
    with pytest.raises(ValueError):
        ir.add_entity("box", "green", {"x": 0, "y": 0, "w": 1, "h": 1})


def test_relation_referential_integrity():
    """Every arrow points to an entity that exists."""
    ir = IR()
    a = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 1, "h": 1})
    with pytest.raises(ValueError):
        ir.add_relation(a["id"], "ent_missing")


def test_remove_entity_cascades_relations():
    """Removing an entity also removes arrows that pointed to it (no orphans)."""
    ir = IR()
    a = ir.add_entity("box", "blue", {"x": 0, "y": 0, "w": 1, "h": 1})
    b = ir.add_entity("box", "blue", {"x": 5, "y": 0, "w": 1, "h": 1})
    ir.add_relation(a["id"], b["id"])
    ir.remove_entity(b["id"])
    assert ir.relations == []


def test_discursive_layer_links_speech_to_entities():
    """The discursive layer records which utterance produced which entity."""
    ir = IR()
    e = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 1, "h": 1}, text="inode")
    utt = ir.add_utterance("agent", "un inode stocke les métadonnées", produced_entity_ids=[e["id"]])
    assert utt["produced_entity_ids"] == [e["id"]]
    assert ir.snapshot()["discursive"]["utterances"][0]["role"] == "agent"


def test_motor_animations_and_orb():
    """The motor layer holds interpolations and the orb state."""
    ir = IR()
    e = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 10, "h": 10})
    ir.animate(e["id"], {"x": 50, "y": 50, "w": 10, "h": 10}, duration_ms=600)
    ir.set_orb(state="thinking", intensity=0.7)
    motor = ir.snapshot()["motor"]
    assert motor["animations"][0]["duration_ms"] == 600
    assert motor["orb"]["state"] == "thinking"

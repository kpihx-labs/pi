"""Tests for the Witness — the visual consciousness (the agent looks at itself)."""

from o_engine.ir import IR
from o_engine.witness import Witness, _overlap


def test_overlap_math():
    """Overlap ratio is normalized by the smaller box."""
    assert abs(_overlap({"x": 0, "y": 0, "w": 10, "h": 10}, {"x": 5, "y": 5, "w": 10, "h": 10}) - 0.25) < 1e-6
    assert _overlap({"x": 0, "y": 0, "w": 10, "h": 10}, {"x": 20, "y": 0, "w": 10, "h": 10}) == 0.0


def test_witness_detects_overlap_and_repairs():
    """The witness sees overlapping same-ink boxes and separates them."""
    ir = IR()
    ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 100, "h": 50})
    b = ir.add_entity("box", "red", {"x": 50, "y": 10, "w": 100, "h": 50})
    report = Witness().inspect(ir)
    assert report.aware is True
    assert any(i["kind"] == "overlap" for i in report.issues)
    assert report.repairs  # the witness actually repaired
    # After repair, the second box was pushed right of the first.
    b_after = ir.entity(b["id"])
    assert b_after["bounds"]["x"] >= 112  # 100 wide + 12 padding


def test_witness_removes_orphan_relations():
    """An arrow pointing to nothing is a broken relation — the witness deletes it."""
    ir = IR()
    a = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 50, "h": 50})
    ir.relations.append(
        {"id": "rel_orphan", "source_id": a["id"], "target_id": "ent_gone", "kind": "points_to", "ink": "red", "created_at": 0}
    )
    report = Witness().inspect(ir)
    assert any(i["kind"] == "orphan" for i in report.issues)
    assert any(r["kind"] == "remove_relation" for r in report.repairs)
    assert ir.relations == []


def test_witness_grows_overflowing_boxes():
    """A label larger than its container is resized by the witness."""
    ir = IR()
    e = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 40, "h": 30}, text="un très long label qui déborde largement")
    report = Witness().inspect(ir)
    assert any(i["kind"] == "overflow" for i in report.issues)
    e_after = ir.entity(e["id"])
    assert e_after["bounds"]["w"] > 40


def test_quality_score_perfect_plane():
    """A flawless plane scores 1.0."""
    ir = IR()
    a = ir.add_entity("box", "red", {"x": 0, "y": 0, "w": 100, "h": 50}, text="a")
    b = ir.add_entity("box", "red", {"x": 200, "y": 0, "w": 100, "h": 50}, text="b")
    ir.add_relation(a["id"], b["id"], kind="points_to", ink="red")
    report = Witness().inspect(ir)
    assert report.score == 1.0
    assert report.narrative  # the agent reports in its own voice


def test_blue_and_red_may_cross():
    """Human and agent inks may cross; same ink must not pile up."""
    ir = IR()
    ir.add_entity("box", "blue", {"x": 0, "y": 0, "w": 100, "h": 50})
    ir.add_entity("box", "red", {"x": 50, "y": 10, "w": 100, "h": 50})
    report = Witness().inspect(ir)
    assert not any(i["kind"] == "overlap" for i in report.issues)

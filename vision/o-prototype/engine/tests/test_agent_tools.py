"""Tests for the tool vector and the agent orchestrator."""

from o_engine.agent import Agent
from o_engine.ir import IR
from o_engine.seal import SealGate
from o_engine.tools import ToolRegistry, register_defaults


def _make_agent(root: str | None = None) -> tuple[Agent, IR, SealGate]:
    ir = IR()
    gate = SealGate()
    tools = ToolRegistry(gate, root=root)
    register_defaults(tools)
    return Agent(ir=ir, gate=gate, tools=tools), ir, gate


def test_tool_list():
    """The tool vector exposes read (live) and write (sealed) tools."""
    agent, _, _ = _make_agent()
    names = [t["name"] for t in agent.tools.list()]
    assert "fs.list" in names and "fs.read" in names
    assert "fs.write" in names and "shell.run" in names


def test_read_tool_works_in_live_phase():
    """Without the circle, read tools are available."""
    agent, _, _ = _make_agent(root="/tmp")
    result = agent.tools.dispatch("fs.list", path=".")
    assert result["ok"] is True
    assert "entries" in result["result"]


def test_write_tool_blocked_in_live_phase():
    """Without the circle, write tools are refused — the gate holds."""
    agent, _, _ = _make_agent(root="/tmp")
    result = agent.tools.dispatch("fs.write", point={"x": 10, "y": 10}, path="o-blocked.txt", content="x")
    assert result["ok"] is False
    assert "write blocked" in result["error"]


def test_write_tool_works_inside_seal():
    """With the circle, write tools execute inside the perimeter."""
    agent, _, gate = _make_agent(root="/tmp")
    gate.seal({"x": 0, "y": 0, "w": 500, "h": 500})
    result = agent.tools.dispatch("fs.write", point={"x": 100, "y": 100}, path="o-sealed.txt", content="O")
    assert result["ok"] is True
    import pathlib

    written = pathlib.Path("/tmp/o-sealed.txt")
    assert written.read_text() == "O"
    written.unlink(missing_ok=True)


def test_write_tool_refused_outside_seal():
    """The circle is the door: a write outside its bounds is refused."""
    agent, _, gate = _make_agent(root="/tmp")
    gate.seal({"x": 0, "y": 0, "w": 50, "h": 50})
    result = agent.tools.dispatch("fs.write", point={"x": 5000, "y": 5000}, path="o-outside.txt", content="x")
    assert result["ok"] is False
    assert "outside the circle" in result["error"]


def test_agent_answers_voice():
    """The agent always answers — it draws or speaks."""
    agent, ir, _ = _make_agent()
    outcome = agent.handle_voice("explique moi ce qu'est un inode")
    assert outcome["spoke"]
    assert outcome["memory"]["nodes"] >= 1  # the exchange entered Conscious
    # The plane now carries red-ink entities.
    assert any(e["ink"] == "red" for e in ir.entities)


def test_agent_projects_filesystem_on_voice():
    """A listing request projects fs entries onto the plane (live phase)."""
    agent, ir, _ = _make_agent(root="/tmp")
    outcome = agent.handle_voice("liste les fichiers du dossier")
    assert any(e["ink"] == "red" and e["kind"] in ("box", "label") for e in ir.entities)
    assert "fichiers" in outcome["spoke"].lower() or "projeté" in outcome["spoke"].lower()


def test_seal_unseal_cycle_through_agent():
    """The full circle: seal -> sealed phase -> unseal -> live."""
    agent, ir, _gate = _make_agent()
    result = agent.handle_seal({"x": 0, "y": 0, "w": 400, "h": 300})
    assert result["phase"] == "sealed"
    assert ir.phase == "sealed"
    result = agent.handle_unseal()
    assert result["phase"] == "live"
    assert ir.phase == "live"


def test_witness_report_in_agent_outcome():
    """The agent looks at what it drew and reports a quality score."""
    agent, _, _ = _make_agent()
    outcome = agent.handle_voice("dessine le schéma d'un système de fichiers")
    assert outcome["report"]["aware"] is True
    assert 0.0 <= outcome["report"]["score"] <= 1.0

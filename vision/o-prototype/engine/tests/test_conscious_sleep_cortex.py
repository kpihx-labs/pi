"""Tests for rest consolidation (sleep) and the cortices."""

from o_engine.conscious.cortex import Cortices
from o_engine.conscious.graph import MemoryGraph
from o_engine.conscious.sleep import Consolidator


def test_consolidator_runs_full_cycle():
    """Rest = aging + diffusion + compression, reported as counts."""
    g = MemoryGraph()
    g.ingest("a", importance=0.9)
    report = Consolidator().consolidate(g)
    assert set(report) == {"aged", "diffused", "compressed"}
    assert report["aged"] >= 1


def test_consolidation_deepens_memory():
    """After rest, supported knowledge sits deeper in the field."""
    g = MemoryGraph()
    n1 = g.ingest("concept important A", importance=0.9)
    g.ingest("concept important B", importance=0.85)
    g.edges.append(type("E", (), {"weight": 0.9, "source_id": n1.id, "target_id": n1.id})())
    Consolidator(diffusion_depth=2).consolidate(g)
    assert n1.layer == 2  # deep


def test_cortices_cross_modal_propagation():
    """Stimulating one cortex activates the others through learned bundles."""
    c = Cortices(modalities=["visual", "auditory", "motor"], size=8)
    c.stimulus("visual", 4, 4, 1.0)
    assert c.activation("auditory").sum() == 0.0
    c.integrate(coupling=0.3)
    assert c.activation("auditory").sum() > 0.0  # the face prepared the voice
    assert c.activation("motor").sum() > 0.0  # and the voice prepared the word


def test_cortices_bundles_strengthen_with_coactivation():
    """Repeated co-activation wires cortices together (Hebb across fields)."""
    c = Cortices(modalities=["visual", "auditory"], size=8)
    before = c.bundles[0, 1]
    for _ in range(10):
        c.stimulus("visual", 4, 4, 1.0)
        c.stimulus("auditory", 4, 4, 1.0)
        c.integrate()
    assert c.bundles[0, 1] > before


def test_cortices_dream_and_surprise():
    """Internal thought + prediction errors exist at the cortex level too."""
    c = Cortices(modalities=["visual", "motor"], size=8)
    c.dream(energy=0.02)
    s = c.surprise()
    assert set(s) == {"visual", "motor"}
    assert all(v >= 0.0 for v in s.values())

"""Tests for the living graph — 3 layers, importance/urgency, evocation."""

from o_engine.conscious.graph import (
    DEEP,
    INTERMEDIATE,
    SUPERFICIAL,
    MemoryGraph,
    cosine,
    embed,
)


def test_embed_unit_norm_and_deterministic():
    """Fingerprints are unit-norm and stable for the same text."""
    import numpy as np

    v1 = embed("inode")
    v2 = embed("inode")
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-9
    assert v1 == v2


def test_cosine_similarity():
    """Similar texts land close in the fingerprint space."""
    a = embed("le chat dort sur le canapé")
    b = embed("le chat dort beaucoup")
    c = embed("l'intégrale de Riemann découpe verticalement")
    assert cosine(a, b) > cosine(a, c)


def test_ingestion_creates_superficial_node():
    """New information enters the superficial layer with importance/urgency."""
    g = MemoryGraph()
    node = g.ingest("les inodes sont les fiches d'identité des fichiers", importance=0.9, urgency=0.2)
    assert node.layer == SUPERFICIAL
    assert node.importance == 0.9
    assert node.urgency == 0.2
    assert g.stats()["nodes"] == 1


def test_evocation_surfaces_relevant_memory():
    """Recall is evocation, not keyword search: closest + important wins."""
    g = MemoryGraph()
    inode = g.ingest("un inode stocke les métadonnées d'un fichier", importance=0.9)
    g.ingest("le laplacien diffuse chaque point vers la moyenne de ses voisins", importance=0.7)
    hits = g.evoke("que contient un inode ?", top_k=2)
    assert hits[0].text.startswith("un inode")
    assert inode.last_evoked_at > inode.created_at  # evocation touched it


def test_aging_fades_weak_strength():
    """Time is an acid: strength decays unless reinforced."""
    g = MemoryGraph()
    node = g.ingest("détail trivial", importance=0.1)
    node.created_at -= 3600 * 10  # pretend 10 hours passed
    g.age_all(rate=0.5)
    assert node.strength < 1.0


def test_diffusion_moves_important_nodes_deep():
    """Supported, important nodes sink toward deeper layers."""
    g = MemoryGraph()
    n = g.ingest("décision architecturale majeure pour le projet", importance=0.9)
    n2 = g.ingest("décision architecturale mineure pour un autre projet", importance=0.85)
    g.edges.append(type("E", (), {"weight": 0.9, "source_id": n.id, "target_id": n2.id})())
    moved = g.diffuse()
    assert any(m.id == n.id for m in moved)
    assert n.layer == INTERMEDIATE


def test_compression_forms_concepts():
    """Close deep nodes fuse into a single abstract concept."""
    g = MemoryGraph()
    for t in ["le chat a quatre pattes", "le chat miaule", "le chat dort beaucoup"]:
        g.ingest(t, importance=0.9)
    g.diffuse(depth=2)
    concepts = g.compress(threshold=0.15)
    assert len(concepts) >= 1
    assert all(c.layer == DEEP for c in concepts)
    assert concepts[0].source == "compression"


def test_restore_roundtrip():
    """The graph survives persistence and reloads its layers."""
    g = MemoryGraph()
    g.ingest("mémoire persistante", importance=0.8)
    snap = g.snapshot()
    g2 = MemoryGraph()
    g2.restore(snap)
    assert g2.stats()["nodes"] == 1
    assert g2.evoke("mémoire")[0].text == "mémoire persistante"

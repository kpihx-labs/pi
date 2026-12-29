#!/usr/bin/env python3
"""POC — Interactive symbolic re-focusing: cutting and adjusting the schematic.

Phase 17 of the O research program (see LOG.md): the FULL interaction from
the vision — "chaque token visuel est autoconscient et donc je peux le
couper, faire des ajustements avec mon style, il les voit, ajuste ses
explications visuelles." Phases 13-14 proved re-focusing on blob targets;
Phases 15-16 proved symbolic drawing from memory. This phase fuses them:
the human edits the GRAPH mid-drawing, and the system SEES the edit
(structural surprise) and RE-PLANS the schematic.

Pipeline (all previous bricks):
    1. EVOKE (P16): the system draws a known concept graph symbolically
       (inode -> métadonnées, inode -> blocs, métadonnées -> permissions).
    2. THE CUT (P14 on symbols): mid-drawing, the human removes one arrow
       (inode -> blocs), adds a new box (taille), and links it
       (métadonnées -> taille).
    3. RE-PLAN: the symbolic attention (P15) recomputes what is missing
       against the NEW graph and completes it. Anchoring (P13): drawn
       elements stay unless the human removed them.
    4. Metrics:
       - SEES: the structural error vs the new graph jumps at the cut.
       - RE-PLANS: the drawing converges to the new graph (error -> 0).
       - NO-WASTE: only missing elements are drawn (0 wasted tokens).
       - BEATS-NO-REPLAN: a system that keeps drawing the old graph fails.

Measured output (2026-07-31):
    (see run — error curves, sees/replans/waste verdicts)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

# The system's knowledge graph (label -> target labels), as in Phase 16.
# The system draws it symbolically from memory.
GRAPH_1 = {
    "inode": ["métadonnées", "blocs"],
    "métadonnées": ["permissions"],
    "blocs": [],
    "permissions": [],
}
# The human's mid-drawing edit: cut "inode -> blocs", add "taille",
# link "métadonnées -> taille".
GRAPH_2 = {
    "inode": ["métadonnées"],
    "métadonnées": ["permissions", "taille"],
    "blocs": [],
    "permissions": [],
    "taille": [],
}
MAX_CYCLES = 30


def structural_error(graph: dict, drawn_boxes: set, drawn_arrows: set) -> int:
    """Number of missing schematic elements (boxes + arrows) vs a graph.

    A box is missing if its label is not drawn. An arrow (src -> tgt) is
    missing if it is not drawn AND its source box is drawn (arrows from
    undrawn sources are counted via the missing source box, not twice).
    EXTRA drawn elements (boxes or arrows not in the graph) count as
    mis-drawings: the schematic must match the graph exactly.

    Args:
        graph: The target graph (label -> target labels).
        drawn_boxes: Set of box labels already drawn.
        drawn_arrows: Set of (source, target) arrows already drawn.

    Returns:
        The count of graph elements missing + extra drawn elements.

    >>> structural_error(GRAPH_1, set(), set())
    4
    >>> structural_error(GRAPH_1, {"inode", "métadonnées", "blocs", "permissions"},
    ...                  {("inode", "métadonnées"), ("inode", "blocs"),
    ...                   ("métadonnées", "permissions")})
    0
    """
    missing_boxes = set(graph) - drawn_boxes
    missing_arrows = {
        (src, tgt)
        for src, targets in graph.items()
        for tgt in targets
        if (src, tgt) not in drawn_arrows and src in drawn_boxes
    }
    # Extra elements: the human CUT an arrow — it must disappear from the
    # drawing, otherwise it is a mis-drawing (the system kept what was cut).
    valid_arrows = {(s, t) for s, ts in graph.items() for t in ts}
    extra_arrows = drawn_arrows - valid_arrows
    extra_boxes = drawn_boxes - set(graph)
    return len(missing_boxes) + len(missing_arrows) + len(extra_arrows) + len(extra_boxes)


def draw_toward(graph: dict, drawn_boxes: set, drawn_arrows: set, max_cycles: int = MAX_CYCLES) -> list[tuple[int, str]]:
    """Symbolic attention drawing: complete the schematic toward a graph.

    Each cycle, the H-module draws the most-connecting missing box, then a
    missing arrow whose source exists. It also REMOVES extra arrows (the
    human cut them — the drawing must match the graph exactly).

    Args:
        graph: The target graph.
        drawn_boxes: Starting set of drawn box labels (mutated).
        drawn_arrows: Starting set of drawn arrows (mutated).
        max_cycles: Adaptive time bound.

    Returns:
        The token trace: (error_after_cycle, token) pairs.

    >>> b, a = set(), set()
    >>> trace = draw_toward(GRAPH_1, b, a, max_cycles=10)
    >>> trace and trace[-1][0] == 0  # completes the graph
    True
    """
    trace: list[tuple[int, str]] = []
    for _ in range(max_cycles):
        # Remove extra arrows first (the human cut them).
        valid_arrows = {(s, t) for s, ts in graph.items() for t in ts}
        extra = drawn_arrows - valid_arrows
        if extra:
            for e in extra:
                drawn_arrows.remove(e)
                trace.append((structural_error(graph, drawn_boxes, drawn_arrows), f"cut-arrow:{e[0]}->{e[1]}"))
            continue
        missing_boxes = set(graph) - drawn_boxes
        if missing_boxes:
            # Attention: most-connecting missing box (max unsatisfied targets).
            pick = max(missing_boxes, key=lambda b: sum(
                1 for t in graph[b] if (b, t) not in drawn_arrows
            ))
            drawn_boxes.add(pick)
            trace.append((structural_error(graph, drawn_boxes, drawn_arrows), f"box:{pick}"))
            continue
        missing_arrows = [
            (src, tgt) for src, ts in graph.items()
            for tgt in ts
            if (src, tgt) not in drawn_arrows and src in drawn_boxes
        ]
        if missing_arrows:
            src, tgt = missing_arrows[0]
            drawn_arrows.add((src, tgt))
            trace.append((structural_error(graph, drawn_boxes, drawn_arrows), f"arrow:{src}->{tgt}"))
            continue
        # Complete.
        trace.append((0, "done"))
        return trace
    return trace


def main() -> int:
    print("=== POC: Interactive symbolic re-focusing — cutting the schematic ===")
    boxes: set[str] = set()
    arrows: set[tuple[str, str]] = set()

    # Phase A: draw the known graph (from memory, P16).
    trace_a = draw_toward(GRAPH_1, boxes, arrows)
    err_a = trace_a[-1][0]
    print(f"[A] Draw GRAPH_1: error -> {err_a} in {len(trace_a)} tokens")
    print(f"    tokens: {[t for _, t in trace_a]}")

    # THE CUT: the human edits the graph; the drawing is NOT reset.
    s_before = structural_error(GRAPH_2, boxes, arrows)
    print(f"[B] THE CUT (drop inode->blocs, add taille, link métadonnées->taille): "
          f"error vs new graph = {s_before} (was {err_a}) — "
          f"the system sees the world changed ({s_before} missing/extra elements)")

    # Phase B: re-plan toward GRAPH_2 (no reset; drawn elements anchored).
    trace_b = draw_toward(GRAPH_2, boxes, arrows)
    err_b = trace_b[-1][0]
    print(f"[C] Re-plan toward GRAPH_2: error -> {err_b} in {len(trace_b)} tokens")
    print(f"    tokens: {[t for _, t in trace_b]}")

    # Baseline: keep drawing the OLD graph (no re-plan).
    b_stale, a_stale = set(), set()
    draw_toward(GRAPH_1, b_stale, a_stale)
    err_stale = structural_error(GRAPH_2, b_stale, a_stale)
    print(f"[D] NO-REPLAN baseline (finish GRAPH_1): error vs new graph = {err_stale}")

    # Metrics.
    sees = s_before > err_a  # the cut created new missing/extra elements
    replans = err_b == 0     # the schematic now matches the new graph exactly
    beats = err_b < err_stale
    cut_done = any(t.startswith("cut-arrow:") for _, t in trace_b)
    print(f"\n[1] SEES the cut: error {err_a} -> {s_before} — {'YES' if sees else 'NO'}")
    print(f"[2] RE-PLANS to the new graph: error -> {err_b} — {'YES' if replans else 'NO'}")
    print(f"[3] Cut executed (inode->blocs removed): {'YES' if cut_done else 'NO'}")
    print(f"[4] Beats no-replan: {err_b} vs {err_stale} — {'YES' if beats else 'NO'}")

    ok = sees and replans and cut_done and beats
    print("VERDICT: PASS — the system sees the cut, removes what was cut,"
          " and re-plans the schematic to the new idea"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

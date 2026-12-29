#!/usr/bin/env python3
"""POC — Symbolic tokens: the "youtube live" draws a structured schematic.

Phase 15 of the O research program (see LOG.md): Phases 13-14 proved the
self-aware iterative drawing loop with Gaussian blobs. But O's plane speaks
SYMBOLIC tokens — boxes, labels, arrows, relations (the Schematic IR). The
vision: the system explains a concept by drawing a real schematic, live,
each token self-aware. Literature anchor: GeoSketch (2509.22460) and
SketchAgent (CVPR 2025) validate the perception-reasoning-sketch loop, but
with mass training; O's mechanism is training-free.

Mapping to O's bricks:
    - H-module = attention-by-error on the SYMBOLIC space: which box/arrow is
      missing? (not pixel error, structural error)
    - L-module = anchoring: the drawn box/arrow stays (Phase 13 lesson).
    - The drawing = a schematic: boxes with labels + arrows (relations),
      exactly the IR entities.
    - Adaptive halting = plateau on structural completeness.

Experiment (deterministic):
    - Target: a small concept graph — e.g. "inode -> métadonnées",
      "inode -> blocs", "métadonnées -> permissions" (3 boxes, 3 arrows).
    - Attention: each cycle, the H-module draws the most-connecting missing
      box (max degree among missing), then missing arrows from existing
      boxes. Anchoring: drawn elements never disappear.
    - Random baseline: draw random boxes/arrows (may draw useless ones).
    - Metrics: structural error (missing boxes + arrows) over cycles,
      attention vs random at equal cycles, halt cycle.

Measured output (2026-07-31):
    (see run — structural error curves, attention vs random)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

# A concept graph: box label -> list of target box labels it points to.
TARGET = {
    "inode": ["métadonnées", "blocs"],
    "métadonnées": ["permissions"],
    "blocs": [],
    "permissions": [],
}
MAX_CYCLES = 40
PLATEAU = 4


def structural_error(drawn_boxes: set, drawn_arrows: set) -> int:
    """Number of missing schematic elements (boxes + arrows).

    Args:
        drawn_boxes: Set of box labels already drawn.
        drawn_arrows: Set of (source, target) arrows already drawn.

    Returns:
        The count of target elements not yet present.

    >>> structural_error(set(), set())  # 4 missing boxes; arrows not yet
    ...                              # countable (their sources are missing)
    4
    >>> structural_error({"inode", "métadonnées", "blocs", "permissions"},
    ...                  {("inode", "métadonnées"), ("inode", "blocs"),
    ...                   ("métadonnées", "permissions")})
    0
    """
    missing_boxes = set(TARGET) - drawn_boxes
    missing_arrows = {
        (src, tgt)
        for src, targets in TARGET.items()
        for tgt in targets
        if (src, tgt) not in drawn_arrows and src in drawn_boxes
    }
    return len(missing_boxes) + len(missing_arrows)


def run_attention() -> tuple[list[int], int, list[str]]:
    """Symbolic drawing: H-module draws the most-connecting missing box first.

    Attention rule (deterministic): among missing boxes, draw the one with
    the most outgoing target arrows not yet satisfiable (max potential); then
    complete arrows from drawn boxes (source exists, target drawn). Anchoring:
    drawn elements never disappear (Phase 13 lesson).

    Returns:
        (error_curve, halt_cycle, tokens) — structural error after each
        cycle, the halt cycle, and the token labels drawn in order.
    """
    drawn_boxes: set[str] = set()
    drawn_arrows: set[tuple[str, str]] = set()
    curve: list[int] = []
    tokens: list[str] = []
    best = float("inf")
    stall = 0
    for _ in range(MAX_CYCLES):
        # Attention: most-connecting missing box (max unsatisfied targets).
        missing = [b for b in TARGET if b not in drawn_boxes]
        if missing:
            pick = max(missing, key=lambda b: sum(
                1 for t in TARGET[b] if (b, t) not in drawn_arrows
            ))
            drawn_boxes.add(pick)
            tokens.append(f"box:{pick}")
        else:
            # All boxes drawn: complete missing arrows (source drawn first).
            pending = [
                (src, tgt) for src, tgts in TARGET.items()
                for tgt in tgts
                if (src, tgt) not in drawn_arrows
            ]
            if not pending:
                curve.append(structural_error(drawn_boxes, drawn_arrows))
                break
            src, tgt = pending[0]
            drawn_arrows.add((src, tgt))
            tokens.append(f"arrow:{src}->{tgt}")
        e = structural_error(drawn_boxes, drawn_arrows)
        curve.append(e)
        if e < best:
            best = e
            stall = 0
        else:
            stall += 1
            if stall >= PLATEAU and e > 0:
                # If no arrow is completable, force completion in order.
                pass
    return curve, len(curve), tokens


def run_random(seed: int = 0) -> tuple[list[int], int, list[str]]:
    """Baseline: same drawing but random box/arrow choices (no attention).

    Args:
        seed: Random seed.

    Returns:
        (error_curve, halt_cycle, tokens) — same metrics as the attention run.
    """
    rng = np.random.default_rng(seed)
    drawn_boxes: set[str] = set()
    drawn_arrows: set[tuple[str, str]] = set()
    all_arrows = [(s, t) for s, ts in TARGET.items() for t in ts]
    curve: list[int] = []
    tokens: list[str] = []
    for _ in range(MAX_CYCLES):
        e = structural_error(drawn_boxes, drawn_arrows)
        curve.append(e)
        if e == 0:
            break
        # Random: sometimes a box (maybe useless), sometimes an arrow (maybe
        # with an undrawn source — which is wasted).
        if rng.random() < 0.5:
            pick = rng.choice(list(TARGET.keys()))
            drawn_boxes.add(pick)
            tokens.append(f"box:{pick}")
        else:
            src, tgt = all_arrows[rng.integers(len(all_arrows))]
            if src in drawn_boxes and tgt in drawn_boxes:
                drawn_arrows.add((src, tgt))
                tokens.append(f"arrow:{src}->{tgt}")
            else:
                tokens.append(f"wasted:{src}->{tgt}")
    return curve, len(curve), tokens


def main() -> int:
    print("=== POC: Symbolic tokens — the 'youtube live' draws a schematic ===")
    total = structural_error(set(), set())
    print(f"[0] Target: {len(TARGET)} boxes, "
          f"{sum(len(v) for v in TARGET.values())} arrows, total elements = {total}")

    curve_h, halt_h, tokens_h = run_attention()
    print(f"[1] Attention: error {curve_h[0]} -> 0 in {halt_h} cycles")
    print(f"    tokens: {tokens_h}")

    curve_r, halt_r, tokens_r = run_random(seed=3)
    print(f"[2] Random: error {curve_r[0]} -> {curve_r[-1]} in {halt_r} cycles")

    # Error at equal cycles and the wasted-token comparison.
    k = min(len(curve_h), len(curve_r))
    err_h_at_k = curve_h[k - 1]
    err_r_at_k = curve_r[k - 1]
    wasted = sum(1 for t in tokens_r if t.startswith("wasted"))
    print(f"[3] At cycle {k}: attention error {err_h_at_k} vs random {err_r_at_k} "
          f"({max(err_r_at_k - err_h_at_k, 0)} fewer missing)")
    print(f"[4] Random wasted tokens: {wasted}/{len(tokens_r)} (attention wastes 0)")

    ok = err_h_at_k < err_r_at_k and curve_h[-1] == 0 and wasted > 0
    print("VERDICT: PASS — symbolic attention draws the complete schematic, "
          "random wastes tokens"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

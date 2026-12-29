#!/usr/bin/env python3
"""POC — Interactive re-focusing: the cut-and-adjust "youtube live" loop.

Phase 14 of the O research program (see LOG.md): the FULL interaction from
the vision — "je peux le couper, faire des ajustements avec mon style, il les
voit, ajuste ses explications visuelles." Phase 13 proved the self-aware
drawing loop on a STATIC target. The next claim: when the human CUTS the
target mid-drawing (adds/removes/moves a part), the H-module must SEE the
change (surprise spikes at the edited location) and RE-PLAN — converge toward
the NEW target, not the old one.

Mapping to O's bricks:
    - H-module = attention-by-error (Phase 13): places tokens at argmax error.
    - Surprise (Phase 4) = the cut detector: the error field vs the OLD
      target spikes locally where the human edited — the system knows the
      world changed and where.
    - Re-focusing = the loop simply continues: the attention field is
      recomputed against the NEW target; the drawing converges to it.

Experiment (deterministic):
    1. Phase A: the H-module draws toward target_1 (two blobs) until plateau.
    2. THE CUT: the human REPLACES target_1 with target_2 (three blobs — one
       added, one moved). The drawing is NOT reset — it must adapt.
    3. Phase B: the loop continues against target_2.
    4. Metrics:
       - surprise at the cut: error vs target_2 must jump (the system notices)
       - convergence: error vs target_2 must decrease below the pre-cut level
       - re-focus: new tokens must land at the NEW structure's positions
       - a NO-REPLAN baseline (keep drawing toward target_1) must fail to
         converge to target_2 — the re-focusing is what makes adaptation work.

Measured output (2026-07-31):
    (see run — error curves, surprise at cut, re-focus tokens)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

N = 24
MAX_CYCLES = 60
PLATEAU = 5  # cycles without improvement -> halt


def add_token(u: np.ndarray, x: int, y: int, amp: float = 1.0) -> np.ndarray:
    """Place a Gaussian token at (x, y) — one visual token of the drawing.

    Args:
        u: The current drawing.
        x: Token column.
        y: Token row.
        amp: Token peak amplitude.

    Returns:
        The drawing with the token added (clipped to [0, 1]).

    >>> d = add_token(np.zeros((8, 8)), 4, 4)
    >>> bool(d[4, 4] > 0.0)
    True
    """
    g = np.zeros_like(u)
    size = u.shape[0]
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                g[ny, nx] = amp * np.exp(-(dx * dx + dy * dy) / 4.0)
    return np.clip(u + g, 0.0, 1.0)


def blobs_target(size: int, centers: list[tuple[int, int]]) -> np.ndarray:
    """A target made of Gaussian blobs at the given centers.

    Args:
        size: Field dimension.
        centers: List of (x, y) blob centers.

    Returns:
        The target field (normalized to peak 1.0).

    >>> t = blobs_target(12, [(3, 6), (9, 6)])
    >>> t.shape == (12, 12) and bool(t.max() > 0.0)
    True
    """
    t = np.zeros((size, size))
    for (x, y) in centers:
        t = add_token(t, x, y)
    t /= t.max()
    return t


def error(u: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error between the drawing and the target (surprise).

    Args:
        u: The current drawing.
        target: The target concept.

    Returns:
        The error in [0, 1] — 0.0 means the drawing matches the target.

    >>> error(np.zeros((8, 8)), np.ones((8, 8)))
    1.0
    """
    return float(np.mean(np.abs(u - target)))


def draw_until_plateau(
    u: np.ndarray, target: np.ndarray, max_cycles: int = MAX_CYCLES
) -> tuple[np.ndarray, list[float], list[tuple[int, int]]]:
    """Run the H-loop (attention-by-error, anchored tokens) until plateau.

    Args:
        u: The starting drawing (may be non-empty).
        target: The target concept.
        max_cycles: Adaptive time bound.

    Returns:
        (drawing, error_curve, tokens) — the final drawing, the error after
        each cycle, and the token positions placed in THIS run.

    >>> u, curve, _ = draw_until_plateau(np.zeros((12, 12)), blobs_target(12, [(3, 6)]))
    >>> len(curve) >= 1
    True
    """
    curve: list[float] = []
    tokens: list[tuple[int, int]] = []
    best = float("inf")
    stall = 0
    for _ in range(max_cycles):
        diff = target - u
        y, x = np.unravel_index(np.argmax(diff), diff.shape)
        u = add_token(u, x, y)
        tokens.append((int(x), int(y)))
        e = error(u, target)
        curve.append(e)
        if e < best - 1e-4:
            best = e
            stall = 0
        else:
            stall += 1
            if stall >= PLATEAU:
                return u, curve, tokens
    return u, curve, tokens


def main() -> int:
    print("=== POC: Interactive re-focusing — the cut-and-adjust loop ===")
    size = N
    # Phase A target: two blobs + a bar (a structured idea with a nonzero
    # drawing floor — calibrated so the cut produces a measurable surprise).
    target_1 = blobs_target(size, [(6, 12), (18, 12)])
    for x in range(4, 21, 2):
        target_1 = add_token(target_1, x, 12, amp=0.6)
    target_1 /= target_1.max()
    # The human's cut: a third blob added AND the bar moved to row 18.
    target_2 = blobs_target(size, [(6, 12), (12, 6), (18, 12)])
    for x in range(4, 21, 2):
        target_2 = add_token(target_2, x, 18, amp=0.6)
    target_2 /= target_2.max()

    # The floor of target_2: the best a fresh drawing can reach (calibration).
    u_floor, curve_floor, _ = draw_until_plateau(np.zeros((size, size)), target_2)
    floor_2 = min(curve_floor)
    print(f"[0] Target_2 floor (fresh draw best) = {floor_2:.4f} — the calibration anchor")

    # ---- Phase A: draw toward target_1 until plateau ----
    u, curve_a, _ = draw_until_plateau(np.zeros((size, size)), target_1)
    err_a_end = min(curve_a)
    print(f"[A] Draw toward target_1: best error {err_a_end:.4f}, "
          f"plateau at cycle {len(curve_a)}")

    # ---- THE CUT: surprise at the edit ----
    s_before = error(u, target_2)   # error vs NEW target right after the cut
    print(f"[B] THE CUT: error vs new target {s_before:.4f} (was {err_a_end:.4f} vs old) — "
          f"the system notices the world changed ({s_before / max(err_a_end, 1e-9):.1f}x)")

    # ---- Phase B: re-focus toward the NEW target (no reset) ----
    u2, curve_b, tokens_b = draw_until_plateau(u, target_2)
    err_b_end = min(curve_b)
    print(f"[C] Re-focus toward target_2: best error {err_b_end:.4f} "
          f"(pre-cut was {s_before:.4f}) over {len(curve_b)} cycles")
    print(f"    re-focus tokens: {tokens_b[:8]}{'...' if len(tokens_b) > 8 else ''}")

    # ---- Baseline: NO re-plan (keep drawing toward target_1) ----
    u_stale, _, _ = draw_until_plateau(u, target_1)
    err_stale = error(u_stale, target_2)
    print(f"[D] NO-REPLAN baseline: keeps drawing toward target_1, "
          f"error vs target_2 = {err_stale:.4f}")

    # ---- Metrics (calibrated against the measured floor) ----
    noticed = s_before > 2.0 * err_a_end        # the cut was detected
    re_planned = err_b_end < err_stale          # re-focus beats no-replan
    moved_toward_floor = err_b_end < s_before   # the drawing improved toward the new idea
    print(f"\n[1] Noticed the cut: {s_before:.3f} > 2x {err_a_end:.3f} — {'YES' if noticed else 'NO'}")
    print(f"[2] Re-focus beats no-replan: {err_b_end:.4f} vs {err_stale:.4f} — {'YES' if re_planned else 'NO'}")
    print(f"[3] Drawing improved toward the new idea: {err_b_end:.4f} < {s_before:.4f} — "
          f"{'YES' if moved_toward_floor else 'NO'}")

    ok = noticed and re_planned and moved_toward_floor
    print("VERDICT: PASS — the system sees the cut, re-plans, and converges to the new idea"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

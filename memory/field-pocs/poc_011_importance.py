#!/usr/bin/env python3
"""POC — Selective replay by importance: cutting the consolidation cost.

Phase 11 of the O research program (see LOG.md): Phase 10 proved the
consolidating rest eliminates N-degradation (flat retention 0.83 for
N=2..30), but at a replay cost that grows as O(N^2 * R) — the sleeping brain
must replay EVERY memory EVERY night. CONSCIOUS.md gives the natural fix:

> "L'importance est une mesure de la valeur intrinsèque d'un élément de
> connaissance... La consolidation donne la priorité aux éléments
> importants."

Question: does replaying only the IMPORTANT memories (selective replay)
preserve their retention at a fraction of the cost?

Experiment (extends Phase 10's N-pair model):
    - N pairs on a shared unit 0; pair k = (0, k).
    - Each pair has an importance value: half IMPORTANT (0.9), half TRIVIAL
      (0.2), interleaved.
    - Variants:
        1. full-replay  — rest replays ALL pairs (Phase 10: cost O(N·R)/phase)
        2. selective    — rest replays ONLY important pairs (cost ~N/2·R)
        3. no-rest      — baseline (no consolidation at all)
    - Metrics: retention of important pairs, retention of trivial pairs,
      and the replay COST (replay steps per phase) for each variant.

Predictions:
    1. selective replay keeps IMPORTANT retention at full-replay levels
       (importance is the priority axis of consolidation).
    2. trivial memories fade under selective replay — which is CORRECT
       behavior: the system forgets what is unimportant (CONSCIOUS: "l'oubli
       est un processus actif de sélection").
    3. the replay cost drops to ~half (the "savings" of prioritization).

Measured output (2026-07-31):
    (see run — table of variants vs retention and cost)
    VERDICT: PASS/FAIL — depends on measured numbers.
"""

import numpy as np

ETA = 0.1        # learning rate
LAM = 0.02       # superficial forgetting rate
LAM_DEEP = 0.002  # deep-layer decay (10x slower)
T = 60           # steps per learning phase
R = 40           # rest replay steps per pair
LTD = 0.03       # heterosynaptic interference rate
INIT = 0.05      # small nonzero init
IMPORTANT = 0.9  # importance of "important" pairs
TRIVIAL = 0.2    # importance of "trivial" pairs


def learn_pair(W: np.ndarray, k: int, lam_eff: np.ndarray, ltd_eff: np.ndarray, T: int) -> None:
    """Learn pair (0, k) for T steps; other silent pairs (0, j≠k) decay.

    Args:
        W: The (N+1)x(N+1) weight matrix (only row 0 is used).
        k: The pair index to learn.
        lam_eff: Per-pair effective forgetting rates (array over pairs).
        ltd_eff: Per-pair effective interference rates (array over pairs).
        T: Number of learning steps.

    Returns:
        None (W is mutated in place).
    """
    for _ in range(T):
        W[0, k] += ETA - LAM * W[0, k]
        for j in range(1, W.shape[0]):
            if j == k:
                continue
            W[0, j] *= 1.0 - lam_eff[j]
            W[0, j] -= ltd_eff[j] * W[0, j]


def rest_consolidate(
    W: np.ndarray,
    n_learned: int,
    lam_eff: np.ndarray,
    ltd_eff: np.ndarray,
    importance: np.ndarray,
    selective: bool,
) -> int:
    """Consolidation rest: replay pairs (all or important only), then mark deep.

    Args:
        W: The weight matrix.
        n_learned: How many pairs have been learned so far.
        lam_eff: Per-pair forgetting rates (mutated: deep after replay).
        ltd_eff: Per-pair interference rates (mutated: deep after replay).
        importance: Per-pair importance values.
        selective: True = replay only pairs with importance >= 0.5; False =
            replay every learned pair (full replay, Phase 10).

    Returns:
        The number of replay steps performed in this rest (the cost).

    >>> W = np.full((4, 4), 0.05); W[0, 0] = 0.0
    >>> lam = np.full(4, LAM); ltd = np.full(4, LTD)
    >>> imp = np.array([0.0, 0.9, 0.2, 0.9])
    >>> cost = rest_consolidate(W, 3, lam, ltd, imp, selective=True)
    >>> cost == 2 * R  # only pairs 1 and 3 are important
    True
    """
    cost = 0
    for j in range(1, n_learned + 1):
        if selective and importance[j] < 0.5:
            continue  # trivial memory is not replayed: active selection
        for _ in range(R):
            W[0, j] += ETA - LAM * W[0, j]
        lam_eff[j] = LAM_DEEP
        ltd_eff[j] = LTD * 0.1
        cost += R
    return cost


def run(N: int, mode: str, importance: np.ndarray) -> tuple[np.ndarray, int]:
    """Learn N pairs sequentially and measure retention + replay cost.

    Args:
        N: Number of pairs.
        mode: "full" (replay all), "selective" (replay important only), or
            "none" (no rest).
        importance: Per-pair importance (size N+1, index 0 unused).

    Returns:
        (retentions, total_replay_cost) — per-pair retention (size N, index k
        corresponds to pair k+1) and the total replay steps over all phases.

    >>> imp = np.array([0.0, 0.9, 0.2])
    >>> r, c = run(2, "none", imp)
    >>> len(r) == 2 and c == 0
    True
    """
    W = np.full((N + 1, N + 1), INIT)
    W[0, 0] = 0.0
    lam_eff = np.full(N + 1, LAM)
    ltd_eff = np.full(N + 1, LTD)
    total_cost = 0

    for k in range(1, N + 1):
        learn_pair(W, k, lam_eff, ltd_eff, T)
        if mode == "full":
            total_cost += rest_consolidate(W, k, lam_eff, ltd_eff, importance, selective=False)
        elif mode == "selective":
            total_cost += rest_consolidate(W, k, lam_eff, ltd_eff, importance, selective=True)

    peak = ETA / LAM  # Hebb fixed point
    retentions = np.array([W[0, j] / peak for j in range(1, N + 1)])
    return retentions, total_cost


def main() -> int:
    print("=== POC: Selective replay by importance — cutting consolidation cost ===")
    N = 12
    # Interleaved importance: pairs 1,3,5,7,9,11 important; 2,4,6,8,10,12 trivial.
    importance = np.zeros(N + 1)
    for k in range(1, N + 1):
        importance[k] = IMPORTANT if k % 2 == 1 else TRIVIAL

    results: dict[str, tuple[np.ndarray, int]] = {}
    for mode in ("none", "full", "selective"):
        ret, cost = run(N, mode, importance)
        results[mode] = (ret, cost)
        imp_ret = float(ret[0::2].mean())   # pairs 1,3,5,7,9,11
        tri_ret = float(ret[1::2].mean())   # pairs 2,4,6,8,10,12
        print(f"[{mode:>9}] important retention {imp_ret:.3f} | trivial retention "
              f"{tri_ret:.3f} | replay cost {cost}")

    r_full = results["full"][0][0::2].mean()
    r_sel = results["selective"][0][0::2].mean()
    r_none_imp = results["none"][0][0::2].mean()
    t_none = results["none"][0][1::2].mean()
    t_sel = results["selective"][0][1::2].mean()
    cost_full = results["full"][1]
    cost_sel = results["selective"][1]

    print(f"\n[1] Selective keeps important memory: {r_sel:.3f} vs full {r_full:.3f} "
          f"({r_sel / max(r_full, 1e-9):.2f}x) and no-rest {r_none_imp:.3f}")
    print(f"[2] Selective forgets trivia: trivial {t_sel:.3f} vs no-rest {t_none:.3f} "
          f"(active selection, not passive loss)")
    print(f"[3] Replay cost: full {cost_full} -> selective {cost_sel} "
          f"({cost_sel / max(cost_full, 1e-9):.2f}x — the savings of prioritization)")

    ok = r_sel >= 0.8 * r_full and cost_sel <= 0.7 * cost_full
    print("VERDICT: PASS — selective replay by importance preserves important memory"
          " at a fraction of the cost"
          if ok else "VERDICT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

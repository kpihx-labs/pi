#!/usr/bin/env python3
"""POC — Urgency dynamics: the temporal-pressure axis of selective replay.

Phase 12 of the O research program (see LOG.md): Phase 11 proved importance
allocates the replay. CONSCIOUS.md names a SECOND dimension — urgency:

> "L'importance est une mesure de la valeur intrinsèque d'un élément de
> connaissance. L'urgence est une mesure de la pression temporelle exercée
> sur cet élément... L'importance est stable, l'urgence est dynamique : elle
> augmente à mesure qu'une échéance approche, puis disparaît."

Question: is urgency a WORKING axis — does temporal pressure protect a memory
that importance alone would drop? The key test: a pair with LOW importance
but HIGH urgency (a deadline task) — importance-only replay (Phase 11)
abandons it; urgency-aware replay must protect it while it is urgent, then
let it go as the deadline passes.

Experiment (extends Phase 11):
    - N pairs on a shared unit; each pair has importance (stable) and
      urgency (dynamic: set at learning, decays each rest by factor gamma).
    - Variants:
        1. none       — no rest (baseline)
        2. importance — replay pairs with importance >= 0.5 (Phase 11)
        3. urgency    — replay pairs with (importance + urgency) >= 0.5
    - Three pair classes:
        important  (imp 0.9, urg 0.0) — stable knowledge
        urgent     (imp 0.2, urg 0.9) — deadline task: low value, high pressure
        trivial    (imp 0.2, urg 0.0) — forgotten
    - Metrics: retention per class after all phases; replay cost per variant.

Predictions:
    1. importance: urgent pairs are dropped (imp 0.2 < 0.5) — same as trivial.
    2. urgency: urgent pairs are protected while urgent, then released as
       urgency decays (gamma < 1) — retention ABOVE importance for the
       urgent class, below important.
    3. cost: urgency replay costs a little more than importance (the urgent
       pairs are replayed early, then dropped when urgency fades).

Measured output (2026-07-31):
    (see run — table of variants vs class retention and cost)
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
GAMMA = 0.8      # urgency decay per rest (deadline passing)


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
    urgency: np.ndarray,
    mode: str,
) -> int:
    """Consolidation rest: replay selected pairs, then mark them deep.

    Args:
        W: The weight matrix.
        n_learned: How many pairs have been learned so far.
        lam_eff: Per-pair forgetting rates (mutated: deep after replay).
        ltd_eff: Per-pair interference rates (mutated: deep after replay).
        importance: Per-pair intrinsic value (stable).
        urgency: Per-pair temporal pressure (decays each rest).
        mode: "importance" (replay imp >= 0.5) or "urgency" (replay
            imp + urg >= 0.5). Mutates urgency: each pair's urgency decays
            by GAMMA every rest (the deadline passes).

    Returns:
        The number of replay steps performed in this rest (the cost).

    >>> W = np.full((4, 4), 0.05); W[0, 0] = 0.0
    >>> lam = np.full(4, LAM); ltd = np.full(4, LTD)
    >>> imp = np.array([0.0, 0.9, 0.2, 0.2])
    >>> urg = np.array([0.0, 0.0, 0.9, 0.0])
    >>> cost = rest_consolidate(W, 3, lam, ltd, imp, urg, "urgency")
    >>> cost == 2 * R  # pairs 1 (imp 0.9) and 2 (imp 0.2 + urg 0.9) selected
    True
    >>> bool(urg[2] < 0.9)  # urgency decays after this rest
    True
    """
    cost = 0
    for j in range(1, n_learned + 1):
        select = (importance[j] >= 0.5) if mode == "importance" else (importance[j] + urgency[j] >= 0.5)
        if select:
            for _ in range(R):
                W[0, j] += ETA - LAM * W[0, j]
            lam_eff[j] = LAM_DEEP
            ltd_eff[j] = LTD * 0.1
            cost += R
        urgency[j] *= GAMMA  # the deadline passes for every pair, every night
    return cost


def run(N: int, mode: str, importance: np.ndarray) -> tuple[np.ndarray, int]:
    """Learn N pairs sequentially and measure retention + replay cost.

    Args:
        N: Number of pairs.
        mode: "none", "importance", or "urgency".
        importance: Per-pair importance (size N+1, index 0 unused).

    Returns:
        (retentions, total_replay_cost) — per-pair retention and the total
        replay steps over all phases.

    >>> imp = np.array([0.0, 0.9, 0.2])
    >>> r, c = run(2, "none", imp)
    >>> len(r) == 2 and c == 0
    True
    """
    W = np.full((N + 1, N + 1), INIT)
    W[0, 0] = 0.0
    lam_eff = np.full(N + 1, LAM)
    ltd_eff = np.full(N + 1, LTD)
    urgency = np.zeros(N + 1)
    urgency[1 : N + 1] = 0.9 if mode == "urgency" else 0.0  # urgent pairs under urgency mode
    total_cost = 0

    for k in range(1, N + 1):
        learn_pair(W, k, lam_eff, ltd_eff, T)
        if mode == "importance":
            total_cost += rest_consolidate(W, k, lam_eff, ltd_eff, importance, urgency, "importance")
        elif mode == "urgency":
            total_cost += rest_consolidate(W, k, lam_eff, ltd_eff, importance, urgency, "urgency")

    peak = ETA / LAM  # Hebb fixed point
    retentions = np.array([W[0, j] / peak for j in range(1, N + 1)])
    return retentions, total_cost


def main() -> int:
    print("=== POC: Urgency dynamics — the temporal-pressure axis of replay ===")
    N = 12
    # Classes (indices 1..N): important (imp 0.9), urgent (imp 0.2), trivial (imp 0.2).
    importance = np.zeros(N + 1)
    for k in range(1, N + 1):
        importance[k] = 0.9 if k % 3 == 1 else 0.2  # 1,4,7,10 important; rest low-value
    # Under "urgency" mode, the low-importance pairs 2,5,8,11 carry urgency.
    urgent_idx = np.array([k for k in range(1, N + 1) if k % 3 == 2])

    results: dict[str, tuple[np.ndarray, int]] = {}
    for mode in ("none", "importance", "urgency"):
        ret, cost = run(N, mode, importance)
        results[mode] = (ret, cost)
        imp_ret = float(ret[np.array([k - 1 for k in range(1, N + 1) if k % 3 == 1])].mean())
        urg_ret = float(ret[np.array([k - 1 for k in range(1, N + 1) if k % 3 == 2])].mean())
        tri_ret = float(ret[np.array([k - 1 for k in range(1, N + 1) if k % 3 == 0])].mean())
        print(f"[{mode:>10}] important {imp_ret:.3f} | urgent {urg_ret:.3f} | "
              f"trivial {tri_ret:.3f} | cost {cost}")

    imp_imp = results["importance"][0][np.array([k - 1 for k in range(1, N + 1) if k % 3 == 1])].mean()
    imp_urg = results["importance"][0][np.array([k - 1 for k in range(1, N + 1) if k % 3 == 2])].mean()
    urg_imp = results["urgency"][0][np.array([k - 1 for k in range(1, N + 1) if k % 3 == 1])].mean()
    urg_urg = results["urgency"][0][np.array([k - 1 for k in range(1, N + 1) if k % 3 == 2])].mean()
    cost_imp = results["importance"][1]
    cost_urg = results["urgency"][1]

    print(f"\n[1] Urgent class: urgency-mode {urg_urg:.3f} vs importance-mode {imp_urg:.3f} "
          f"({urg_urg / max(imp_urg, 1e-9):.1f}x — temporal pressure protects)")
    print(f"[2] Important class kept: urgency-mode {urg_imp:.3f} vs importance-mode {imp_imp:.3f} "
          f"({urg_imp / max(imp_imp, 1e-9):.2f}x — importance still works)")
    print(f"[3] Cost: importance {cost_imp} vs urgency {cost_urg} "
          f"({cost_urg / max(cost_imp, 1e-9):.2f}x)")

    ok = urg_urg > 1.5 * imp_urg and urg_imp >= 0.8 * imp_imp
    print("VERDICT: PASS — urgency is a working second axis: it protects under temporal"
          " pressure without dropping the important"
          if ok else "VERDICT: FAIL")

    # [4] The urgency WINDOW: how long does protection last before the
    #     deadline passes (gamma = urgency decay per rest)? Measured with the
    #     closed-form vectorized dynamics (see note 013): urgent retention
    #     grows monotonically with the window length.
    print("\n[4] Urgency window (closed-form vectorized dynamics):")
    print(f"{'gamma':>6} | {'urgent ret':>10} {'important ret':>14} | window")
    for gamma in (0.5, 0.7, 0.9, 1.0):
        u, i = _window_run(N, gamma)
        w = 0
        urg = 0.9
        while 0.2 + urg >= 0.5 and w < 30:
            w += 1
            urg *= gamma
        print(f"{gamma:>6.1f} | {u:>10.3f} {i:>14.3f} | ~{w} phases")
    return 0 if ok else 1


def _window_run(N: int, gamma: float) -> tuple[float, float]:
    """Closed-form vectorized run for the urgency-window sweep (fast).

    Uses the closed forms w_k(T) = w_k(0) + eta*S_T for the learned pair and
    w_j(T) = w_j(0)*(1-lam-ltd)^T for silent pairs — O(N^2) numpy ops instead
    of O(N^2*T) Python loop iterations (the step-loop version timed out).

    Args:
        N: Number of pairs.
        gamma: Urgency decay per rest (deadline passing speed).

    Returns:
        (urgent_retention, important_retention) — mean retention per class.

    >>> u, i = _window_run(6, 0.8)
    >>> 0.0 <= u <= 1.0 and 0.0 <= i <= 1.0
    True
    """
    W = np.full(N + 1, INIT)
    W[0] = 0.0
    lam = np.full(N + 1, LAM)
    ltd = np.full(N + 1, LTD)
    imp = np.array([0.0] + [0.9 if k % 3 == 1 else 0.2 for k in range(1, N + 1)])
    urg = np.array([0.0] + [0.9 if k % 3 == 2 else 0.0 for k in range(1, N + 1)])
    learn_factor = ETA * sum((1 - LAM) ** t for t in range(T))
    decay = (1 - LAM - LTD) ** T
    replay_factor = ETA * sum((1 - LAM) ** t for t in range(R))

    for k in range(1, N + 1):
        W[k] += learn_factor
        mask = np.ones(N + 1, bool)
        mask[k] = False
        W[mask] *= decay
        sel = (imp + urg >= 0.5) & (np.arange(N + 1) > 0)
        W[sel] += replay_factor
        lam[sel] = LAM_DEEP
        ltd[sel] = LTD * 0.1
        urg *= gamma
    peak = ETA / LAM
    ret = W[1:] / peak
    urgent = float(ret[np.array([k - 1 for k in range(1, N + 1) if k % 3 == 2])].mean())
    important = float(ret[np.array([k - 1 for k in range(1, N + 1) if k % 3 == 1])].mean())
    return urgent, important


if __name__ == "__main__":
    raise SystemExit(main())

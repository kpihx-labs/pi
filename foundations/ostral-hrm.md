# foundations/ostral-hrm.md — dual-plane geometry, mute decisions, L0/L1/L2 & HRM

> Unified English synthesis of the OSTRAL vision, its 8 research notes, 9 DF experimental scripts,
> and the SOTA watch (`geometry`, `graphs-fields`, `hrm`, `visual-spatial`, `control`, `adjacent`).
> OSTRAL is O's **southern twin**: where O masters collaborative exchange (sheet, two inks,
> circle), OSTRAL builds the *thinkable geometric latent*. Sibling, not fork; cross-pollination
> requires explicit provenance.

---

## 1. The thesis: a quantum-pixel Euclid world

The first citizen is not a token and not a chat bubble — **the point**. A black-on-white pixel
lattice ("quantum" means *grainy by design*, like Minecraft blocks: an atomic mark the model can
fully master with its hands, not a new physics paper). From the point: segment, ray, infinite
line; from lines: plane figures, intersections, incidences, congruences, parallels, angles; then
all of Euclid, mastered as acts. **3D is earned from geometric properties** (how plane figures
relate, how solids project, how silhouettes intersect, how position is recovered from incidence
and occlusion) — not imported as a black-box mesh library.

Once geometry is fused, the model learns **projection**: mapping a 3D figure or camera image into
the black-and-white lattice. Curriculum: (1) master the plane, (2) master space through the plane,
(3) ground in the real camera (first photos/diagrams, then live perception), (4) **live in the
latent** — every plan, doubt and repair becomes a geometric act, with language a secondary
subtitle.

| Axis | O (`o-protocol.md`) | OSTRAL |
|---|---|---|
| Medium | infinite sheet, blue/red inks | black-on-white pixel lattice (Euclid) |
| Control | binary seal (live / sealed, circle) | geometric legality (incidence holds / fails) + gesture seal; **voice never seals alone** |
| Truth | Schematic IR + living field | L1 entities/relations + L2 notions (not L0 bitmaps) |
| Consciousness | Witness on schematic IR + Conscious field | automatic consciousness: **understand / keep / reject** geometric episodes |
| Literature | single `LITERATURE.md` | domain `SOTA/` watch |
| Experiments | `research/poc/` (24) | `research/df/` (9 + browser E2E) |

---

## 2. Dual-plane corpuscular foundation

**Vision and voice are both wave at the sensor and corpuscular in the mind.**

| Layer | Vision | Voice |
|---|---|---|
| Sensor (wave) | light / camera | microphone pressure |
| Bridge | optics / edge hypotheses | STFT / Fourier short-time |
| Mind (corpuscle) | pixel `(x,y)` + Euclid acts | cell `(t,f)` or atom `(t,f,scale,…)` |
| Act | construct / intersect / reject | bind / evoke / reject |
| Render (optional) | black marks | vocoder from discrete codes |

Common attention is a **shared clock `t*`** binding marks on both planes into one event:
`e(t*) = {t*, V: geometric marks, A: acoustic marks (may be ∅), link, verdict: keep|reject}`.
Mute session: `A = ∅`. Dance: crayon + speech forced `link` at the same `t*`. Evoke: rich `A`
alone recalls stored `V`. Diffusion / large generative models stay peripheral (global prior,
render); truth and security are **incidence and reject on corpuscles — millimeter, not mood**.
Provisional model path accepted by the operator: **M1 → M2** (Euclid lattice first, voice as
optional shadow plane; event graph used as a learning index, not as founding object).

SOTA anchors (`adjacent.md`): Spectrogram Patch Codec (arXiv 2509.02244 — 4×4 mel patches
quantized into one codebook, closest cousin of "corpuscular voice as image"), Discrete Audio
Tokens survey (arXiv 2506.10274 — EnCodec, SoundStream, WavTokenizer as *transport* alphabet).
Vocal grain family (TF patch vs Gabor vs codec) remains explicitly unchosen.

---

## 3. Mute-first open visual communication (teach → test)

**Communication is co-drawing with a tiny gesture alphabet, not a catalog of named concept
buttons.** A menu `[Midpoint] [Center] [Perp] …` is a closed universe: finite, no learning, no
infinity, and a dispatch table that short-circuits L1/L2. The open pattern is
`finite gestures + unlimited figures + lessons + tests on novelty`:

| Gesture | Meaning |
|---|---|
| Point / tap | **ostension** — "this" / focus |
| Segment between foci | **link** |
| Closed loop | **accept / seal / keep** |
| Cross | **reject** (logged as anti-skill) |
| `?` near focus | **query** — the model must propose |

Dialogue loop: `human mark → Witness → model proposes mark → human accept | reject | query`.
**Teach**: draw segment $S_i$, draw midpoint $M_i$, accept; sometimes draw false $M'$ and reject.
**Test**: draw a novel segment $S^*$ never seen, place `?`, do *not* draw the midpoint; the model
proposes $\hat M$ and the human judges. Generalization = success on **novel poses / orientations**,
not replay of training drawings. Curriculum: point → line/segment → incidence → circle →
relations (parallel, perpendicular) → polygons → constructions → axioms played via `?` +
accept/reject. Voice entry order: **mute → shadow → dance → evoke**. Control is geometric
accept/reject + Witness; seal is geometric; `control.md` records this as operator-validated
internal SOTA, not a paper.

---

## 4. L0 / L1 / L2, latent storage, and the attention family

**Do not store learning as bitmaps.** Display is L0 (pixels), truth is L1 (entities + relations),
notions live in L2 (pose-invariant latents). World state:
$\mathcal{S} = (E, R, F, t^*)$ with $E$ (points, segments, circles, figures), $R$ (endpoint,
incident, midpoint, parallel, cycle), $F$ (focus), $t^*$ (session clock).

Example (segment + midpoint): `E={A:Point, B:Point, M:Point, S:Segment}`,
`R={endpoint(S,A), endpoint(S,B), midpoint(S,M)}`. Rotate the drawing 37°: **L0 changes
entirely; L1 relations and the L2 "midpoint" notion stay**. L2 tokens are built from type +
relative geometry + relational neighborhood, never raw bitmaps as identity; deep skills are
attractors where many accepted episodes (varied poses) cluster, rejects form anti-basins.
Serialized: current $\mathcal{S}$, episodes `(before, acts, after, keep|reject)`, skills; render
is disposable.

**SE(2) discipline** — equivariant channels (point coordinates, segment orientation) for
reconstruction; invariant channels (3-side cycle, midpoint relation type) for notions.
Set Transformer (Lee et al., ICML 2019) handles permutation-invariant entity attention;
Geometric Algebra Transformer / SE(2) multivector attention (GATr line, e.g. DriveGATr
CVPR 2026 arXiv 2604.01466) handles pose-robust encoding (`geometry.md`).

**Attention family:**

| Scope | Mechanism | Role |
|---|---|---|
| Intra-session | classical attention over geometric tokens: entity/set, geometric SE(2), focus, construction | fast dialogue and proposal $\delta\mathcal{S}$; workhorse |
| Intra-problem depth / inter-session history | **HRM-shaped H/L hierarchy** | slow plan over curricula / skills, fast refinement on current figure, restart on plan update |

Learning loop: `parse/act → L1 → encode → attentions → L2 → propose δS → Witness → human
accept|reject → episode + contrastive L2 update → (later) rest replay`. Losses: imitation on
taught constructions in an invariant frame, contrastive keep/reject, relation prediction, and
**hold-out on novel poses** as the true open-world metric. Non-goals: learning from L0 alone,
named UI buttons per Euclid concept, forking O's Laplacian stack without measurement.

---

## 5. HRM — hierarchical reasoning and memory

Dedicated SOTA deep dive (`SOTA/hrm.md`): Wang, Li, Sun et al., *Hierarchical Reasoning Model*,
[arXiv:2506.21734](https://arxiv.org/abs/2506.21734) (2025; `github.com/sapientinc/HRM`).

**What it establishes.** LLMs are architecturally shallow: fixed depth limits hard polynomial /
tree-search reasoning, and CoT is a brittle, data-hungry, high-latency crutch. HRM couples two
recurrent latent modules: **H** (slow abstract planning, updated once per cycle) and **L** (fast
detailed computation, every timestep). L converges to a *local* equilibrium conditioned on frozen
$z_H$; H then updates from L's final state and **restarts L toward a new equilibrium** —
**hierarchical convergence**, effective depth $\sim NT$ without RNN early stall or vanishing
gradients. Training uses a **one-step gradient at equilibrium** (`O(1)` memory, no BPTT, local
credit assignment), plus adaptive halting via Q-learning. **~27M parameters, ~1000 examples, no
pretraining, no CoT**: near-perfect Sudoku / maze, strong ARC versus much larger CoT models.

**OSTRAL mapping:** L = fast intra-session propose/repair on the current L1 graph; H = slow
curriculum plan, skill choice, re-focus; halting = Witness-clean / plateau; O(1) local gradient =
compatible with online keep/reject episodes; flat attention over all past episodes lacks
structure, so H-state should organize historical memory. **Adjacent to O**: O used HRM-inspired
hierarchical convergence for drawing (`poc_013_hierarchical.py`, `poc_014_interactive.py` —
attention-by-error as H, anchoring as L, plateau halting), OSTRAL re-anchors the same paper on
geometric tokens + episode memory; cite both logs, never copy numbers as dogma.

---

## 6. Automatic consciousness: understand, keep, reject

OSTRAL's memory objects are **geometric episodes** (constructions, proofs by figure, projection
attempts, camera groundings, accept/reject decisions), not text or scalar tension alone. Every
construction passes through **look → understand → keep-or-reject → (optionally) narrate**:

1. **Understand** — classify the act (point created, lines meet, solid projected, camera edge mapped).
2. **Keep** — strengthen what is consistent, repeated, useful or marked important.
3. **Reject** — first-class, not a failure to hide: illegal construction → refuse, explain by
   figure, offer repair; ambiguous incidence → ask / enumerate cases; projection that cannot lift
   to any solid → reject the mapping; camera hypothesis breaking known lengths/angles → reject or
   re-estimate. Memory stores rejects as **anti-skills**: "I have seen this false parallel before."

Three depths over geometric episodes (surface = current construction / last frame; interval =
recent figures and drills; deep = fused Euclid repertoire and stable projection recipes). Rest
replays important constructions and rejections, compresses redundant constructions into concepts
("parallel transport of a segment"), protects urgent skills. O's consolidating-rest result is a
hypothesis to **re-measure on geometric curricula**, not to import as dogma.

---

## 7. Measured experimental floor (DF 001–009, C1–C14)

**POC-1 (notes 005–006, `df_001`–`df_005`, browser MCP):** L1 IR of points/segments and
`endpoint`/`midpoint`/`focus` relations; L0 128×128 black-on-white raster (disk r=2, Bresenham),
deterministic and disposable; mute alphabet only (no `midpoint` button); intra-session scaled
dot-product attention over entity tokens; keep/reject mean embeddings as HRM stub.

| Claim | Result |
|---|---|
| C1 point + L0 ink | `points=1`, `ink_pixels=13` |
| C2 segment + endpoints | `segments=1`, `endpoint_rels=2` |
| C3 Witness midpoint (N=50) | precision `1.0`, recall `1.0` |
| C4 analytic novel poses (N=30) | mean relative error `0.000000` |
| C4 learner novel poses (N=30) | `0.004433` (bar ≤ `0.05`) |
| C5 reject memory | false-propose rate `0.225 → 0.000` |
| C6 L2 pose stability | mean cosine `1.0000` **after theory correction** |
| C7 API / browser MCP | `error_rel=0`, `ink=93`; `ostend→link→?→accept`, `keep=1` |

**Theory corrected by measurement:** `005` claimed `sin2θ, cos2θ` were rotation-stable; C6
first run gave `mean_cos_rotated=0.6397` FAIL. Those features are only *direction-flip*
invariant; the true SE(2) invariant core for a lone segment is `[|AB|, 1_query]`. Updated
encoder → `1.0000` PASS. Method rule re-enforced: **the measurement corrects the theory**.

**Phase 3 stress (notes 007–008, `df_006`–`df_009`)** — because POC-1 stopped too early: C7
had used `mode=analytic` + `fetch`, one skill, a `u=0.5` residual prior, and flat memory. Gaps
G1–G6 were attacked directly:

| Claim | Result |
|---|---|
| C8 blind learner (no midpoint prior; absolute `(u,v)`) | `mean_err_rel=0.027` (N=40 novel, bar ≤ `0.08`) |
| C9 adversarial lengths `[0.05,0.15] ∪ [1.2,1.6]` | `0.027` (bar ≤ `0.10`) |
| C10 incidence Witness (N=80) | P=R=`1.0` |
| C11 perpendicular **foot** (second skill, no named button) | `0.024` (N=30) |
| C12 HRM-stub H top-k invariant cosine retrieval | hit@3 = `1.000`; error `flat=0.015` vs `hrm=0.031` (both ≤ `0.08`) |
| C14 session persistence / memory transfer | `0.021` |
| C13 **real canvas clicks** + link/?/accept buttons | `accept pt_4 | ink=93 | keep=1` |

**Honest LIMIT:** for the nearly pose-invariant midpoint skill, H-retrieval did *not* beat flat
mean on error (`0.031` vs `0.015`). Hit@3 by length works; an error gain needs skills where
retrieved neighbors matter more, or stronger H features — a mixed-skill must-win DF is the next
design (circle primitive, skill-conditioned H, broader curriculum).

---

## 8. How OSTRAL unifies into π

- Confirms **L0/L1/L2 separation** as a general π law: display is never identity; truth is
  relational and pose-invariant.
- Supplies the **mute open protocol** (finite gestures + unlimited constructions + teach→test)
  as a model for π's visual/agentic consent and calibration without named command buttons.
- Extends **Law 3** with first-class *rejection* ("I don't know" / "this is illegal" as an
  output and a memory object, not a hidden exception).
- Extends **Law 4** with HRM-shaped hierarchy: fast local attention within a session, slow
  structured H state across sessions — the same two-clock logic as `IDEAS.md` §0, instantiated
  over geometric episodes.
- Keeps **voice strictly secondary** (TF corpuscles bound at `t*`; never a seal), consistent
  with O's voice-first collaboration: two sibling surfaces, one contract discipline.

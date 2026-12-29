# foundations/conscious-field.md — memory as a living field

> Unified English distillation of the Conscious manifesto and the synthesis article *Du Laplacien
> au geste*. Quantitative proofs for every claim: [`../memory/FIELD_SYNTHESIS.md`](../memory/FIELD_SYNTHESIS.md)
> and the 24 runnable scripts in [`../memory/field-pocs/`](../memory/field-pocs/README.md).

---

## 1. The forgotten problem: intelligence without memory is a reflex

LLMs ingest billions of tokens once, then freeze. Every subsequent conversation starts from the
same static snapshot; the context window is a **cache, not a memory**, and a larger window does
not change that. It cannot distinguish a decision that must be kept for weeks from a detail that
should fade in five minutes; everything receives the same weight.

The brain does something structurally different. Learning modifies the network itself —
**distributed memory**, no separation between processor and store:

- learning is continuous (each interaction changes the network),
- forgetting is gradual (weak connections decay; a spectrum, not a binary threshold),
- recall is a **reconstruction** from the current state (contextual, malleable, alive),
- importance is intrinsic to the dynamics (charged events persist, trivia fades).

The image is a **field** in the agricultural sense: a surface that receives, grows, bears the
texture of everything that passed through it. A memory is not at one address; it is the
configuration of the whole topography. The field is never empty and never static.

---

## 2. Three layers, two modes, two axes

| Depth | Timescale | Character |
|---|---|---|
| **Superficial** | seconds → hours | the present: detailed, vivid, fragile; working memory |
| **Intermediate** | hours → days | notable conversations, recent decisions; bridge between ephemeral and durable |
| **Deep** | years | stabilized knowledge, faces, language, automated skills; cognitive identity |

The layers blend like sediment turning to stone: the present descends through repetition and
importance; the deep can be reactivated by a new event. Three nested timescales: **present**
(awake ingestion), **interval** (rest consolidation: aging, strengthening, diffusion),
**night** (compression into concepts).

**Awake / rest.** Continuous online ingestion needs *rest* as part of learning, not a pause from
it. Awake: rapid intake, shallow links, immediate reaction. Rest (a detected lull): natural
forgetting (weak traces fade, never deleted), diffusion from superficial to deeper layers,
reinforcement of important/urgent traces, compression of semantically close deep nodes into one
abstract concept that inherits all neighbors. Without rest, the superficial layer overflows,
recent input overwrites the old, and interference accumulates.

**Importance vs urgency**, two independent continuous dimensions:

- *Importance*: relatively stable intrinsic value (an architectural decision vs the color of a
  cup). Governs replay priority and depth of integration.
- *Urgency*: dynamic temporal pressure (a meeting in an hour vs an anniversary in months); rises
  toward a deadline, drops after. Governs immediate accessibility and the protection window.

---

## 3. The discrete scaffold: a living graph

A directed graph of knowledge fragments, complementary to the continuous field:

- **Ingestion**: each observation becomes a node with a compact summary and a **semantic
  fingerprint** $f \in S^{d-1}$ (hashed character n-grams, deterministic and network-free), plus
  importance and urgency. Edges link close fingerprints. The node enters the superficial layer.
- **Evocation (not keyword search)**: the query becomes a fingerprint; ranking by cosine kernel
  $\langle q, f_n\rangle$ combined with importance, urgency, recency and strength retrieves a
  *reconstruction*, influenced by connection strength, age and current state. The same stimulus
  can evoke different echoes depending on what was learned since.
- **Consolidation**: aging weakens unused nodes, diffusion links superficial nodes to intermediate
  and deep ones, and compression fuses close deep nodes into the shared abstract essence — the
  formation of concepts ("a hundred cats → one concept of cat") that enables generalization.

**Measured:** precision@3 = `0.90` on 50 memories, beating keyword overlap on 27/30 queries;
compression `50 → 10` concepts (`80%`) preserves recall at `0.90`; on real session data retrieval
`5/5`, compression `56 → 16` (`71%`), recall `5/5`. The known weakness is **lexical
fingerprints fail paraphrases** (`0.353` own group vs `0.483` other), partially closed by LLM
canonicalization of *both* memory and query (`+0.10..+0.30` across 4 runs, stochastic range;
`0.38 → 0.75` mean analogy precision in the live engine, eliminating the spurious "filtre"
analogy). The architecture answer is **hybrid**: deterministic n-gram baseline always available,
LLM enrichment when a key is present.

---

## 4. From graph to continuous field

The graph is a useful discrete approximation; the brain is continuous — an activation surface
where every experience is a perturbation reconfiguring the whole topography.

### The local rule: Laplacian diffusion

$$\frac{\partial u}{\partial t} = \alpha\nabla^2 u - \beta u + S(x,t),\qquad
u^{k+1}_{i,j} = u^k_{i,j} + h\alpha(\Delta u)^k_{i,j} - h\beta u^k_{i,j}$$

Every point tends toward the mean of its 4 neighbors (diffusion), unreinforced activation decays
at rate $\beta$ (natural forgetting), and $S$ injects stimuli. Two theorems, both confirmed by
the POC:

- **Stability (CFL):** non-divergence iff $h \le 2/(8\alpha+\beta)$; monotone decay iff
  $h \le 1/(8\alpha+\beta)$. (The first draft bound $1/(4\alpha+\beta)$ was *disproved by the
  measurement* and corrected — the method working.)
- **Spectral selectivity:** mode factor $\rho_k = 1 - h\alpha\lambda'_k - h\beta$, with
  $\lambda'_k \in [0,8]$. Low frequencies (patterns) persist; high frequencies (details/noise)
  fade. Measured analytic = empirical `0.9956 = 0.9956` for mode (1,1); (15,15) `0.7994`;
  peak `1.0000 → 0.1862` in 200 steps; forgetting $\beta=0.05$ decays peak to `0.0237` in 500.

**Why attention is this operator.** The transformer attention matrix is a graph adjacency;
$A - I = -L_{\mathrm{rw}}$ is a Laplacian diffusion step (arXiv 2507.21040); softmax attention is
the equilibrium of drift–diffusion (Curry 2025); attention, diffusion maps and magnetic Laplacians
are regimes of one Markov geometry (Candanedo 2604.09560); multi-head attention is a connection
walk (arXiv 2607.10677); DIFFormer derives attention from energy-constrained diffusion. **The
same operator, in the online continuous regime where transformers cannot operate.**

### Plasticity: Hebb with a natural ceiling

$$w_{ij}(t+1) = w_{ij}(t) + \eta\,a_i a_j - \lambda\,w_{ij}(t)$$

Pure Hebb diverges; the forgetting term is the brain's "natural ceiling". Contraction gives a
unique fixed point $w^*_{ij} = (\eta/\lambda)c_{ij}$ with geometric rate $(1-\lambda)^t$, and a
selectivity corollary: the weight ratio of correlated to independent pairs equals the ratio of
co-activation probabilities $p/q$. **Measured:** analytic `1.0` = empirical `1.0000`; max weight
stable at `1.0` after 5000 steps; within-cluster `0.7244` vs cross-cluster `0.3617`; noise
rejection `0.2244` vs `0.7244` = `3.2×` against predicted `p/q = 0.6/0.2 = 3.0`.
Alternative stabilizers: adaptive per-cell threshold, Oja-style normalization, HLOP projection,
SNAP sigmoidal growth (see below).

Together: **activation flows along learned paths (diffusion), and paths strengthen where
activation co-occurs (Hebb).**

---

## 5. Prediction, surprise, and primitive consciousness

The field predicts its own next state with the same Laplacian rule:
$\hat u = u + h\alpha\Delta u - h\beta u$; **surprise** is the mean absolute prediction error
$S = \frac{1}{N^2}\sum|\hat u_{i,j} - u^{\mathrm{actual}}_{i,j}|$, and stimuli pull the field
toward the observation via $u \leftarrow u + \lambda(u_s - u)$.

**Measured:** regular stimulus surprise `0.0171 → 0.0014` (`−91.9%`, the field learns its world);
novelty spike `0.0014 → 0.0659` (`~47×`, the "brutal awakening"); re-adaptation `−97.9%`;
random noise stays `~0.0472` with no trend (nothing learnable, nothing learned).

This closes the **"se regarder penser"** loop without a separate self-reflection module: the field
compares its own prediction with reality, is surprised, and is transformed by the error. In the
absence of external stimulus, activation is sustained internally (remanence, cross-field
propagation, spontaneous combination) — internal thought, simulation, creative recombination.
Surprise is the learning signal: what is already predicted needs no learning; what is unexpected
rewrites the topology.

---

## 6. Cortices, integration, and memory becoming action

A single uniform field has limited capacity. Specialized coupled fields (**cortices**: visual,
auditory, somatosensory / tactile, motor) each have their own dimensions and local dynamics,
joined by **learned cross-modal bundles** $B$: $u_i \leftarrow u_i + \kappa B[i][j]u_j$ with Hebb
across fields $B[i][j] \leftarrow B[i][j] + \eta\langle u_i,u_j\rangle - \delta B[i][j]$.

Smaller, richer **integration zones** combine several fields into a unified representation
(face + name, warmth + red, lip movement + phonemes). Once bundles are learned, a single-modality
stimulus **evokes** the others (a face recalls a voice; a song recalls a place), and if a motor
cortex connects to effectors (speech, drawing), evocation becomes **production** — the
"baby sees father → hears name → says *papa*" chain, with no rule ever written.

**Measured:** visual-only stimulus drives motor `0.0000 → 3.7182`; V→A bundle `0.1500 → 0.5917`
(`+295%` over 12 co-activations); baby chain motor energy `8.4198` = `4.06×` the unlearned
baseline (`2.0761`, identical protocol, one variable different).

---

## 7. Consolidation is the load-bearing mechanism

The central claim — *learn continuously online without ever losing what was learned* — was proven
quantitatively on sequential interference (heterosynaptic LTD on a shared unit):

| Regime | Retention of A | Acquisition of B | Reading |
|---|---|---|---|
| control (no interference) | `0.2976` | `1.0000` | natural forgetting only |
| plain Hebb | `0.0478` | `1.0000` | **catastrophic forgetting** (6× worse than natural decay) |
| **consolidating rest** | **`0.9119`** (`19×` plain) | **`1.0000`** | **no tradeoff** |
| SNAP sigmoidal | `0.2066` | `0.2014` | protects partially but starves new learning |

**Capacity (N pairs on a shared unit):** plain capacity is **N=2** (oldest dies by N=3, mean
retention ∝ `1/N`: `0.061` at N=12, `0.025` at N=30). Rest stays **flat `0.83±0.01` for
N=2..30**, oldest pair constant `0.827` — a **qualitative regime difference**, not a numeric
improvement. The bottleneck shifts from interference to replay computation `O(N²·R)`.

**Importance** turns that bottleneck into an allocation policy: replaying only important memories
keeps their retention at exactly the full-replay level (`0.830 = 0.830`) while forgetting trivia
to the no-rest baseline (`0.117 = 0.117` — *active selection*, not passive loss) at **`0.54×`
replay cost** (`3120 → 1680`).

**Urgency** is a working second axis: a low-importance but high-urgency deadline task goes from
`0.008` (importance-only drops it) to `0.535` (`63.7×`) while important retention is unchanged
(`0.829 = 0.829`). Retention follows the protection window monotonically — `0.008` at γ=0.5
(~2 phases) → `0.041` at γ=0.9 (~11) → `0.596` at γ=1.0 (never released). **Urgency is a clock,
and the clock controls the memory.**

---

## 8. Output is the field; the field is shared

"La sortie du système est le champ lui-même": the sheet's living background *is* the state of the
memory. Measured: session traces grow energy `0 → 85.6` (`+21.4` per drawn entity); in silence
diffusion evolves it (`85.6 → 84.0` in 10 steps); surprise `34.3×` on novelty; on the real
surface `7` heartbeat ticks reached the canvas and `1943` blue-violet heat pixels were painted.

**Two inks, one memory**: Phase 26's field only received the agent's red draws — `handle_stroke`
never passed `drew` to `_remember`, so the human was an observer, not a participant. The one-line
root fix let the **blue stroke seed the same field** (`+17.1`), red joined (`+17.1`), blue survived
the heartbeat, blue region `13.10` = red region `13.10`; E2E `11.1 → 31.6`. Inks distinguish
*ownership of the gesture*, not a partition of the mind. Semantic seeding generalized this to
every act (voice, seal, stroke): each event lands at a position derived from its fingerprint, so
close meanings land close — **the field is only as semantic as its fingerprint** (`corr −0.06`
lexical vs `−0.31` MiMo-semantic).

---

## 9. Union, synthesis, and honest limits

All five bricks cohere on one memory stream with a division of labor discovered by measurement
(blending six blobs into one field saturates it; the **field is the superficial layer, the graph
is the full history**, the cortices bind modalities). Synthetic union: retrieval `5/6`, novelty
`2.6×`, binding `9.1×`, compression `24 → 6` (`75%`) with retrieval `5/6`. Real-session union
(14 utterances, 4 sessions, 5 topics): retrieval `5/5`, binding `3.8×`, compression `56 → 16`
(`71%`) with `5/5`, topic-shift surprise `1.5×` (weak because of lexical topic overlap — a data
property that motivated semantic enrichment).

The thesis of *Du Laplacien au geste*: **O uses the same operator as transformer attention
(the Laplacian) in the regime transformers cannot reach — continuous, online, memory = the
field** — with zero mass training. The 28 proven foundations run from that operator to the
self-aware interactive drawing and the memory made visible; the full chain
`speak → ingest → evoke → draw → adjust → re-focus → audit → narrate` runs on the real surface.

**What Conscious is not:** not a vector database (the index serves the dynamics), not an LLM
long-term cache, not a saved JSON file (persistence is necessary, but the process is the essence;
it learns even while resting), not a recommender, not a frozen language model.

**Honest limits:** (1) lexical n-gram fingerprints miss paraphrases; LLM canonicalization helps
partially (+`0.10..+0.30`) at the cost of calls; (2) 2D projection loses fingerprint structure
(SOM-style layout is an open track); (3) deterministic drawing sometimes echoes the query text;
(4) real microphone/TTS needs a non-headless browser; (5) replay cost grows `O(N²)` and will
eventually become the capacity ceiling; (6) OSTRAL's HRM-stub retrieval has not yet beaten flat
mean on a pose-invariant skill.

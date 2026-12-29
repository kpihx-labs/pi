# memory/FIELD_SYNTHESIS.md — the 30-phase living-field research program

> One structured, zero-loss synthesis of `research/notes/001–030`, `LITERATURE.md` and
> `LOG.md` from the unified O research program. All prose in English; every measured number
> is preserved with its runnable pointer in [`field-pocs/`](field-pocs/README.md).
> Phase numbers below are the original 1–30; note numbers `001`–`030` map 1:1 to phases.
> Companion distillations: [`../foundations/conscious-field.md`](../foundations/conscious-field.md)
> (theory), [`../foundations/o-protocol.md`](../foundations/o-protocol.md) (surface).

---

## 0. The central thesis and the method

**Attention in transformers is graph diffusion — the Laplacian is its generator**
(arXiv 2507.21040; Curry, *Diffusion-Based Attention*, Zenodo 18004599; Candanedo,
*The Diffusion–Attention Connection*, 2604.09560; arXiv 2607.10677 connection Laplacian;
DIFFormer, JMLR 26:23-1672). The research program uses **that same operator in the regime
transformers cannot reach**: continuous, online, one sample at a time, memory = the field,
zero mass training, no train/inference split. Across 30 measured phases (24 deterministic POCs,
72 engine pytest + 27 doctests, browser E2E) the program proves: the field learns without
catastrophic forgetting, the memory becomes visible as the sheet's background, and the system
draws what it knows with per-token self-auditing.

**Enforced method rules** (each one learned from a violated contrast or a disproved theory):

1. **Contrasts differ in exactly one variable** — violated 3× (P5 iteration counts, P7 merged
   cortices, P9 forgetting calibration); each caught by the numbers.
2. **Thresholds calibrated below the analytic fixed point**, or replaced by distributional
   checks (P2 `0.8` above fixed point `0.36`; P10 impossible `rest_cap is not None`; P13
   absolute halt; P14 floor calibration).
3. **The measurement corrects the theory** — when POC and theorem disagree, POC wins until the
   theorem is fixed (P1 CFL bound, P13 diffusion-in-loop, OSTRAL C6).
4. **Stochastic bricks get multiple runs**, reported as a range, never a lucky point (P8).
5. **Calibration before comparison** — the control must leave room for the effect (P9).
6. **No claim without a number** — verdict lines printed by deterministic, seeded scripts.

---

## 1. Field Dynamics & Plasticity (notes `001`, `002`, `003`, `005`, `006`)

### `001` — Attention is diffusion (foundation check, no POC)
Combinatorial Laplacian $L=D-A$, random-walk $L_{\mathrm{rw}}=I-D^{-1}A$. Transformer update
contains $X \leftarrow (A-I)X = -L_{\mathrm{rw}}X$ and replacing $A$ by $A-I$ *improves*
validation (arXiv 2507.21040). Softmax attention = equilibrium of drift–diffusion; finite-time
heat kernel $K_t=e^{-tL}$ is a special case with better calibration/robustness (Curry). Attention
= diffusion maps = magnetic Laplacians (Candanedo 2604.09560); MHA = connection walk
(2607.10677); energy-constrained diffusion (DIFFormer). **Consequence:** the field is the same
operator in the online continuous regime — learning is never frozen, memory is the topography,
stability is explicit (forgetting + adaptive threshold), and **output is the field itself**.
A passive Laplacian converges to uniformity; Hebbian correction carves the preferential paths.

### `002` — Laplacian field: model, theorems, measurement (`poc_001_laplacian.py`)
$\partial_t u = \alpha\nabla^2u - \beta u + S$; 4-neighbor discrete Laplacian + explicit Euler
with step $h$. **Theorem 1 (CFL):** bounded iff $h \le 2/(8\alpha+\beta)$; monotone iff
$h \le 1/(8\alpha+\beta)$ — the draft bound $1/(4\alpha+\beta)$ was *disproved* by mode (15,15).
**Theorem 2 (spectrum):** $\rho_k = 1 - h\alpha\lambda'_k - h\beta$, $\lambda'_k \in[0,8]$;
low frequencies persist, high fade. Measured: bounded `[0,1]` over 200 steps (`max 0.9801`);
peak `1.0000 → 0.1862`; neighbor `(16,17)` `0.0000 → 0.1051`; forgetting $\beta=0.05$
decays to `0.0237` in 500 steps; analytic = empirical mode (1,1) factor `0.9956`, mode
(15,15) `0.7994`; CFL `h(8α+β)=0.2025 ≤ 2`.

### `003` — Hebbian plasticity: fixed point, stability, correlation (`poc_002_hebbian.py`)
$w_{ij}(t+1) = w_{ij}(t) + \eta a_i a_j - \lambda w_{ij}(t)$. **Theorem:** unique fixed point
$w^*_{ij}=(\eta/\lambda)c_{ij}$, geometric convergence $(1-\lambda)^t$, bounded by
$\max(w(0), \eta c/\lambda)$ (the "natural ceiling"). **Selectivity corollary:**
$w^*_{ij}/w^*_{ik} = p/q$. Measured: fixed point `1.0000` = analytic `1.0`; max weight `1.0`
after 5000 steps; within-cluster `0.7244` vs cross-cluster `0.3617`; noise rejection `0.2244`
vs `0.7244` = `3.2×` vs theory `p/q = 0.6/0.2 = 3.0`; calibrated seed check `10/10` > `0.3`
(a `>0.8` check was impossible above the `0.36` fixed point; `0.5` gave `7/10`).

### `005` — Prediction & surprise (`poc_004_surprise.py`)
Predict the next state with the *same* Laplacian rule $\hat u = u + h\alpha\Delta u - h\beta u$;
surprise $S = \frac{1}{N^2}\sum|\hat u - u_{\mathrm{actual}}|$; stimuli integrate
$u \leftarrow u + \lambda(u_s-u)$. Measured: regular `0.0171 → 0.0014` (`−91.9%`);
novelty spike `0.0014 → 0.0659` (`~47×`); re-learning `−97.9%`; random noise stays `~0.0472`
with no trend. Limit: linear Laplacian predictor only; a learned predictor (predictive coding)
is open.

### `006` — Cortices & cross-modal propagation (`poc_005_cortices.py`)
Coupled Laplacian fields with learned bundles $B[i][j]$:
$u_i \leftarrow u_i + \kappa B[i][j]u_j$,
$B[i][j] \leftarrow B[i][j] + \eta\langle u_i,u_j\rangle - \delta B[i][j]$.
Measured: visual-only stimulus drives motor `0.0000 → 3.7182`; V→A bundle `0.1500 → 0.5917`
(`+295%` after 12 co-activations); "baby says papa" chain motor energy `8.4198` = **`4.06×`**
the unlearned `2.0761` (same protocol; the first contrast had varied iteration counts and
saturated at 64.0). Even weak bundles propagate; learning multiplies it ~4×.

---

## 2. Memory Scaling & Consolidation (notes `004`, `007`–`013`)

### `004` — Living graph: evocation kernel & consolidation (`poc_003_living_graph.py`)
Nodes carry compact text + unit-sphere semantic fingerprint (deterministic hashed character
n-grams). Evocation score $s(n)=2\langle q,f_n\rangle + 1.0\,\mathrm{importance}
+ 0.5\,\mathrm{urgency} + 0.3\,\mathrm{recency} + 0.2\,\mathrm{strength}$ — a positive-definite
linear kernel, not a heuristic. Compression threshold `0.85` calibrated from intra-group `≈0.97`
vs max inter-group `≈0.78`. Measured: precision@3 `0.90` on 50 memories; beats keyword on
`27/30`; `50 → 10` concepts (`80%` reduction) preserves `0.90` recall by similarity; paraphrase
query `0.353` own vs `0.483` other (**measured lexical limit**). Two metric bugs caught:
`i % 10` vs `i // 5` group mapping (`0.12 → 0.90`), and post-compression precision by array
index (`0.36` artefact → `0.90` honest); truncated-concatenation concept text diluted
embeddings (`0.403 → 0.353`), fixed by deduplicated essence.

### `007` — The union: five bricks, one stream (`poc_006_union.py`)
6 topics × (text + spatial blob), one run: retrieval `5/6`, novelty surprise `2.6×`
(`0.0453` learned vs `0.1174` novel), binding `9.1×` (`21.000` vs `2.320`), compression
`24 → 6` (`75%`) with retrieval `5/6`. **Structural discovery from a failed first attempt:**
blending six blobs into one 16×16 field saturated the space (familiar `0.0673` vs novel
`0.0686` — no signal). The fix is architectural, not numeric: **the field is the superficial
layer (the recent), the graph is the full history** — CONSCIOUS's three-layer design emerged
from measurement. No brick needed modification.

### `008` — Real session data through the union (`poc_007_realdata.py`)
14 real utterances, 4 sessions, 5 topics, 56 nodes. Retrieval `5/5`; binding `3.8×`
(`8.833` vs `2.320`); compression `56 → 16` (`71%`) with `5/5`; topic-shift surprise only
`1.5×` (`0.0846` vs `0.1285`) because of lexical overlap between topics — a **data property**
that motivated fingerprint enrichment. Third occurrence of the same contrast error: merging
speech + schema into ONE field collapsed contrast to `1.3×`; separate source/target fields →
`3.8×`.

### `009` — LLM semantic enrichment (`poc_008_llm_enrichment.py`, requires LLM key)
10 topical groups, 10 paraphrase queries with no lexical overlap, ~20 bounded LLM calls
canonicalizing 3–5 keywords on both sides. Baseline precision@1 `0.40`; enriched `0.50–0.70`
over 4 runs (first run `0.70`, `+0.30`; reruns `0.60`, `0.50`, `0.70` → **range `+0.10..+0.30`,
always positive, amplitude stochastic** even at temperature 0). 3/10 hard paraphrases still miss:
canonicalization narrows the lexical gap but cannot create overlap for truly disjoint words.
**Architectural decision:** hybrid — n-gram deterministic baseline always available, LLM
enriches when a key is present; gain documented as a range, never assumed.

### `010` — Sequential interference & the consolidating rest (`poc_009_snap.py`)
Core claim of CONSCIOUS. Two associations on shared unit 0, A=(0,1), B=(0,2), heterosynaptic
LTD; $\eta=0.1,\lambda=0.02,T=60,R=40,\mathrm{LTD}=0.03,\mathrm{INIT}=0.05$ so natural
forgetting is *partial* (`control 0.2976`). Variants differing in one variable:

| Variant | retention_A | acquisition_B |
|---|---|---|
| control | `0.2976` | `1.0000` |
| plain Hebb | `0.0478` (**catastrophic**) | `1.0000` |
| **rest** (replay + deep diffusion, 10× slower decay & interference) | **`0.9119` (19×)** | **`1.0000`** |
| SNAP sigmoidal | `0.2066` | `0.2014` |

**Rest wins on both axes with zero acquisition tradeoff.** Honest nuance to SNAP 2026:
sigmoidal plasticity protects partially but starves new learning. Two calibration errors caught:
`T=200,λ=0.05` made natural forgetting total (interference unmeasurable); SNAP from `W=0`
cannot learn (`W(1-W)=0`), fixed by `INIT=0.05`.

### `011` — Capacity scaling (`poc_010_capacity.py`)
N pairs `(0,k)` sharing unit 0; oldest-pair and mean retention for N=2..30. **Plain capacity =
N=2** (oldest `0.002` at N=3; mean `0.061` at N=12, `0.025` at N=30, ∝ `1/N`). **Rest:
flat `0.83±0.01` for N=2..30, oldest constant `0.827`** — a **qualitative regime difference**,
no N-degradation in range. Bottleneck shifts from interference to replay cost `O(N²·R)`.
Verdict bug caught: demanded `rest_cap is not None` when rest never falls below `0.5`.

### `012` — Selective replay by importance (`poc_011_importance.py`)
N=12 interleaved important (0.9) / trivial (0.2), three variants:

| Variant | important | trivial | replay cost |
|---|---|---|---|
| none | `0.006` | `0.117` | `0` |
| full | `0.830` | `0.835` | `3120` |
| **selective** | **`0.830` (1.00× full)** | **`0.117` (no-rest level)** | **`1680` (`0.54×`)** |

Importance is the **allocation policy for consolidation**; forgetting trivia is **active
selection**, not passive loss. Cost becomes `O(N·R·f)` with `f` the important fraction.

### `013` — Urgency dynamics (`poc_012_urgency.py`)
Three classes: important (`imp 0.9, urg 0`), urgent (`imp 0.2, urg 0.9`), trivial. Urgency-mode
protects urgent `0.008 → 0.535` = **`63.7×`** while important stays `0.829 = 0.829` (independent
axes, additive rule `imp + urg ≥ 0.5`), at `2.07×` cost (`1200 → 2480`). **Window law**
(closed-form vectorized dynamics after the step-loop timed out): urgent retention `0.008`
(γ=0.5, ~2 phases) → `0.041` (γ=0.9, ~11) → `0.596` (γ=1.0, never released; counter bounded
at 30). **Urgency is a clock, and the clock controls the memory.**

---

## 3. Symbolic / Evoked / Two-Inks & the Protocol Loop (notes `014`–`018`, `021`, `024`–`030`)

### `014` — Hierarchical convergence: "youtube live" drawing (`poc_013_hierarchical.py`)
HRM-inspired (arXiv 2506.21734): H = attention-by-error (`argmax(target − drawing)`), L =
local anchoring (no destructive diffusion), adaptive halting by plateau (5 stalled cycles).
Measured: attention best error `0.0473` vs random `0.1227` at cycle 6 = **`2.59×`**; improves
`0.102 → 0.0459`, halts at 13 cycles; token order traces the target's anatomy (left bar, right
bar, center). **Two design errors caught:** diffusion in the drawing loop *destroyed* tokens
(error rose `0.2582 → 0.2725`) — diffusion belongs to memory consolidation, drawing anchors;
absolute halt `eps=0.01` never fires (floor `~0.13`) — halting must be relative.

### `015` — Interactive re-focusing (`poc_014_interactive.py`)
Phase A draws target_1 to plateau (`0.0478`); **THE CUT** swaps in target_2 without resetting:
error vs new target `0.2672` = **`5.6×` surprise**; re-focus `0.1788` beats no-replan `0.3296`
by **`1.8×`**; fresh-draw floor `0.0259`. **Honest discovery:** re-focus does not reach the
fresh floor — old anchored tokens resist; **the system adapts, it does not erase its memory**
(consolidation resolves the conflict later by importance/urgency). Target-too-easy error caught
(floor 0 → surprise only `1.3×`).

### `016` — Symbolic tokens: the loop IS the Schematic IR (`poc_015_symbolic.py`)
Target 4 boxes + 3 arrows (`inode → métadonnées, blocs`; `métadonnées → permissions`).
Symbolic attention (most-connecting missing box first, then arrows once sources exist) completes
in **7 useful tokens, zero waste** (error `5 → 0` in 8 cycles); random wastes `9/40` and never
completes (error `1` at cycle 40). Order follows structure. Matches GeoSketch / SketchAgent with
**zero mass training**. Bugs caught: `len()` on a generator; arrows from undrawn sources
double-counted.

### `017` — Evoked drawing: KNOW → EVOKE → DRAW (`poc_016_evoked.py`)
12 concepts ingested into the living graph; evocation finds inode's neighbors `3/4`,
convolution's `2/3`; **analogies beat random for both**; 9 tokens, all known, 0 invalid.
CONSCIOUS feeds O: the system draws what it knows, not an arbitrary target. "Réseau" appears as
a weak-but-real lexical analogy — the known fingerprint limit.

### `018` — Interactive symbolic re-focusing (`poc_017_symbolic_refocus.py`)
Fuses P14 + P15 + P16: human drops arrow `inode→blocs`, adds box `taille`, links
`métadonnées→taille`. Cut is **SEEN** (`error 0 → 3`); exact re-plan in 4 tokens
(`cut-arrow:inode->blocs`, `box:taille`, `arrow:métadonnées->taille`, `done`), `error 0` vs
no-replan `3`. Extra drawn elements count as errors (no-waste principle extended). Zero training.

### `021` — The engine's youtube live (E2E, `engine/tests/test_youtube_live.py`, 6 tests)
`Agent.ingest_knowledge` + `Agent._draw_evoked` + `knowledge.ingest` WS event wire the research
into the real Schematic IR: ingest 10 concepts → evoke → draw 3 red boxes + 2 arrows with
per-token Witness (`score 1.0`) → narrate; 60 engine pytest pass. Caught: running ingest in a
separate process gave its own module-level `SESSION`, so the server never received knowledge —
**ingestion is a first-class protocol event**, not a side import. Weak lexical analogy "filtre"
flagged for P21.

### `024` — Voice round-trip (E2E, `engine/tests/test_knowledge_ws.py`)
`knowledge.ingest` narrates + reports memory stats, rejects empty dicts; browser E2E: ingest 5
concepts → `voice.final` "explique-moi ce qu'est un inode" → **3 red boxes** on the real sheet →
`narration` with `speak: true` → surface `speechSynthesis` (19 voices) wired. Full audio +
graphic loop closed; 64 tests + 25 doctests. Headless Chrome keeps no audio active (mechanism
verifiably wired); starlette TestClient WS broken with httpx → real uvicorn server.

### `025` — Graded partial edits (E2E, `engine/tests/test_edits_ws.py`, 3 tests)
`entity.move` (x `200 → 280`, "J'ai déplacé… score `1.00`") and `entity.relabel` ("J'ai
renommé…"), with spatial + semantic Witness auditing and honest narration; unknown IDs return
structured errors. 67 tests + 25 doctests. Human hand-adjustments are first-class protocol events.

### `026` — The full session (one browser E2E flow)
One continuous flow: ingest 5 convolution concepts → voice "explique-moi ce que sont les
convolutions" → 6 red boxes → `entity.move` (**witness sees the overlap, score `0.88`**) →
`entity.relabel` « convolution 2D » (**semantic witness honestly reports the broken relation**)
→ final plane verified. Known refinement: deterministic draw echoes the query text as a box.

### `027` — The field as interface (`poc_021_field_interface.py` + E2E)
CONSCIOUS's most visual claim: **"the output is the field itself."** Energy `0 → 85.6`
(`+21.4` per drawn entity); alive in silence `85.6 → 84.0` over 10 diffusion steps; surprise
`34.3×` on novelty (`0.0022` vs `0.0742`); 24×24 render `max 0.974, std 0.139`. E2E: 7
`conscious.tick` heartbeats reached the sheet, `1943` blue-violet heat pixels painted. The
drawing happens *on* the memory field.

### `028` — Two inks, one memory (`poc_022_two_inks.py` + engine test + E2E)
Root wiring fix: `Agent.handle_stroke` passes `drew=[entity]` to `_remember`, so the human's
**blue** stroke seeds the same field as the agent's **red** draws. Blue `0 → 17.1`, red
`17.1 → 34.3`, heartbeat `34.3 → 33.7` (blue survives), blue region `13.10` = red region
`13.10`; E2E `11.1 → 31.6`. 68 tests + 25 doctests. Lesson: when a new participant joins,
check every path into memory.

### `029` — Semantic seeding (`poc_023_semantic_seeding.py` + engine tests)
`Agent._seed_field` / `_canonical`: every human action (voice, seal, stroke) seeds the field at a
position from its semantic fingerprint. **Field is only as semantic as its fingerprint:**
lexical `corr −0.06` (noise dominates) vs MiMo-semantic `−0.31`, family distance `2.2` vs cross
`3.6`. First projection used raw dims 0–1 (variance `0.008/0.003`, everything in one corner) —
fixed with a seeded Johnson–Lindenstrauss projection. 70 tests + 26 doctests.

### `030` — The real-data loop: the child meets the world (`poc_024_real_book.py` + E2E)
`Agent.ingest_book` / `book.ingest` WS: raw text segmented by the system, ingested into graph +
field. POC: 166 words → 13 fragments, 13 nodes, field `0 → 51.5`, `3/3` top fragments carry the
book's concepts, 4 boxes drawn. E2E: "J'ai lu le livre et j'ai retenu 5 fragments" [5 nodes,
**10 self-wired edges**] → voice "explique-moi les convolutions" → 3 red boxes. 72 tests +
27 doctests. Caught: a literal "understood" check (exact word "convolution") failed while the
top-3 fragments were all on-topic — fixed the check, not the system.

---

## 4. Witness & Semantic Engine (notes `019`, `020`, `022`, `023`)

### `019` — The self-aware Witness (`poc_018_witness.py`)
O.md's core claim: *"the human never receives a schema the agent has not looked at."*
EVOKE → DRAW with an injected defect (overlap + orphan arrow) → LOOK (`score 0.75`, 2 issues)
→ REPAIR (`nudge: blocs`, `remove-arrow: inode->ghost`) → RE-LOOK (`1.00`, zero residual) →
NARRATE in O's voice. Delivery is gated by a clean second look. Two coding errors caught:
`removed` computed *after* filtering arrows (always empty); `"nudge" in repairs` vs `"nudge:
blocs"` prefix check. Mirrors the engine's `witness.py` (spatial audit: overlaps, orphans,
orientation, label overflow).

### `020` — Per-token self-awareness (`poc_019_per_token.py`)
The vision's exact claim: *"not that it emits an image and then looks at it — every visual token
is self-aware."* Defect at token 3 (`c` overlaps `a`), then tokens `d`, `e` near the zone.
Post-hoc: defects `[0,0,1,1,1]`, **3 total defects ever**. Per-token: `(before, after)`
`[(0,0),(0,0),(1,0),(0,0),(0,0)]`, **1 total defect**, repair `['nudge: c']` at the source
immediately. Peak was equal (`1=1`); the real difference is **duration and total** — awareness
is *when you act*, not when you look. Anchored by DSVD / Streaming-VR (EMNLP 2025), training-free.

### `022` — Semantic enrichment in the engine (E2E, `Agent.semantic_witness` precursor)
`MemoryGraph.ingest(fingerprint_text=)` + `LLMAdapter.canonicalize()` + canonicalizing the
**query** in `_draw_evoked`. Mean analogy precision `0.38 → 0.75` (**+0.38**; inode `0.50→0.75`,
convolution `0.25→0.75`); "filtre" gone; LLM mode drew a 10-box pedagogical inode schematic
(Numéro d'inode, Permissions rwx, Propriétaire/Groupe, Timestamps, Taille, Pointeurs vers blocs).
Caught: canonicalizing only the memory side gave **`+0.0`** — both sides required (P8 lesson).

### `023` — The semantic witness (`poc_020_semantic_witness.py` + engine E2E)
A well-spaced schematic with a **wrong relation** (`inode → permissions`, never learned) passes
the spatial witness at `1.0`. `Agent.semantic_witness()` checks each drawn relation against the
memory's analogical structure (source↔target fingerprint closeness, no external verifier,
no training): flags `'unknown relation: inode -> permissions'` and removes **only** it,
leaving the drawing matching memory. Engine E2E: 3 red boxes, "NONE — everything drawn is
known"; 62 tests + 25 doctests. Self-awareness includes **meaning**, not only geometry.

---

## 5. Complete phase → evidence index (zero-loss navigation)

| Phase / Note | Brick | POC or proof | Headline measured result |
|---|---|---|---|
| 1 / `001` | Attention = diffusion | literature | Laplacian is the generator of attention |
| 1 / `002` | Laplacian field | `poc_001_laplacian.py` | CFL `h≤2/(8α+β)`; analytic = empirical `0.9956` |
| 2 / `003` | Hebbian plasticity | `poc_002_hebbian.py` | `w*=(η/λ)c` exact; S/N `3.2` vs `3.0` theory |
| 3 / `004` | Living graph | `poc_003_living_graph.py` | precision@3 `0.90`; `50→10` preserves recall |
| 4 / `005` | Prediction & surprise | `poc_004_surprise.py` | `−91.9%`, `~47×` novelty, noise unlearned |
| 5 / `006` | Cortices | `poc_005_cortices.py` | V→A `0.15→0.59`; baby chain `4.06×` |
| 6 / `007` | Union | `poc_006_union.py` | `5/6`, `2.6×`, `9.1×`, `24→6`; field = superficial |
| 7 / `008` | Real O data | `poc_007_realdata.py` | `5/5`, `3.8×`, `56→16`, topic-shift `1.5×` |
| 8 / `009` | LLM enrichment | `poc_008_llm_enrichment.py` | `0.40 → 0.50–0.70` (`+0.10..+0.30`, 4 runs) |
| 9 / `010` | Interference & rest | `poc_009_snap.py` | plain `0.05`; rest `0.91` (`19×`), acquisition `1.0` |
| 10 / `011` | Capacity scaling | `poc_010_capacity.py` | plain N=2; rest flat `0.83±0.01`, N=2..30 |
| 11 / `012` | Selective replay | `poc_011_importance.py` | `0.830 = 0.830` at `0.54×` cost |
| 12 / `013` | Urgency dynamics | `poc_012_urgency.py` | `63.7×` urgent; monotone window law |
| 13 / `014` | Hierarchical convergence | `poc_013_hierarchical.py` | attention `2.59×` random; anchoring + plateau |
| 14 / `015` | Interactive re-focus | `poc_014_interactive.py` | surprise `5.6×`; re-focus `1.8×`; adapts, never erases |
| 15 / `016` | Symbolic tokens | `poc_015_symbolic.py` | complete graph, 7 useful tokens, 0 waste |
| 16 / `017` | Evoked drawing | `poc_016_evoked.py` | analogies beat random; 9 tokens, 0 invalid |
| 17 / `018` | Symbolic re-focus | `poc_017_symbolic_refocus.py` | cut seen `0→3`; exact re-plan in 4 tokens |
| 18 / `019` | Witness | `poc_018_witness.py` | `0.75 → repair → 1.00` before delivery |
| 19 / `020` | Per-token awareness | `poc_019_per_token.py` | `(1,0)` at token 3; 1 defect vs 3 post-hoc |
| 20 / `021` | Engine youtube live | `test_youtube_live.py` + E2E | WS ingest → evoke → per-token draw → narrate; 60 tests |
| 21 / `022` | Semantic engine | engine + E2E | analogy `0.38→0.75`; "filtre" gone; 10-box schematic |
| 22 / `023` | Semantic witness | `poc_020_semantic_witness.py` + E2E | spatial `1.0` blind; semantic removes only unknown |
| 23 / `024` | Voice round-trip | `test_knowledge_ws.py` + E2E | speak→ingest→draw(3)→narrate→TTS (19 voices) |
| 24 / `025` | Graded edits | `test_edits_ws.py` + E2E | `entity.move` `200→280`, score `1.00`; `entity.relabel` |
| 25 / `026` | Full session | browser E2E | one flow; move score `0.88`; honest semantic report |
| 26 / `027` | Field as interface | `poc_021_field_interface.py` + E2E | `0→85.6`, `34.3×`, `1943` heat pixels |
| 27 / `028` | Two inks, one memory | `poc_022_two_inks.py` + E2E | blue `+17.1` = red `+17.1`; E2E `11.1→31.6` |
| 28 / `029` | Semantic seeding | `poc_023_semantic_seeding.py` + engine | `corr −0.06` lexical vs `−0.31` semantic |
| 29 / `029` | Mini-article | distilled in `../foundations/conscious-field.md` | 28 foundations, zero-training differentiator, limits |
| 30 / `030` | Real-data loop | `poc_024_real_book.py` + E2E | 166 words → 13 fragments, `0→51.5`, 10 self-wired edges |

---

## 6. Literature watch (from `LITERATURE.md`, deduplicated)

| Work | What it establishes | Anchor in π |
|---|---|---|
| **HRM** (arXiv 2506.21734, 2025) | H/L two-timescale recurrence, hierarchical convergence, O(1) local gradient, adaptive halting; 27M params, ~1000 samples, no pretraining/CoT | P13–P14 drawing loop; OSTRAL inter-session hierarchy (`../foundations/ostral-hrm.md`) |
| **OCL SLR** (Bidaki et al., arXiv 2501.04897, 2025; 81 approaches, 83 datasets) | replay is the dominant anti-forgetting family; sparse retrieval + generative replay named open | rest = biologically grounded replay (P9–P12); π relaxes disjoint-label condition (shared unit 0) |
| **SERENA** (PMLR 330:657-671, 2026) | frozen specialized "concept cells", no replay buffer, SOTA online incremental | parallels deep concept compression (P3), but freezes where π re-consolidates — open: when is freezing better? |
| **Continual learning surveys** (Neural Networks 195:108226, 2025; Artif. Intell. Rev. 2026) | taxonomies of catastrophic forgetting: replay / regularization / isolation | context for the importance/urgency replay allocation |
| **Attention ↔ diffusion** (arXiv 2507.21040; Curry Zenodo 18004599; 2604.09560; 2607.10677; DIFFormer JMLR 26) | attention *is* graph diffusion, Laplacian / heat kernel generator | foundation of `001`, `002`, `005` |
| **GeoSketch** (2509.22460), **SketchAgent** (CVPR 2025), **Sketch-Plan-Generalize** (2404.07774) | interactive perception–reasoning–sketch loops, sequential semantic strokes, continual concept programs | validate the "youtube live" paradigm — but require SFT/RL/frontier LLM; π's P13–P17 achieve it training-free |
| **DSVD / Streaming-VR** (EMNLP 2025) | real-time hallucination detection + local rollback; ~1.95× faster than full verification; 37.6% of errors propagate from early tokens | P19 per-token awareness: 1 defect vs 3, immediate source repair, training-free |

**Reading queue still open:** Friston predictive coding / free energy, Helmholtz machines, Hopfield
attractor capacity, Coifman & Lafon diffusion maps, Hinton spatial/communication ideas, deep
equilibrium fixed-point math.

---

## 7. Open tracks (deduplicated from `IDEAS.md` and `LOG.md`)

- **Fingerprints:** hybrid n-gram ⊕ LLM keyword blending; direct latent embedding (no keyword
  step); compression threshold sweep; cached canonical forms to cut LLM calls.
- **Field theory:** free-energy / Helmholtz formulation; surprise on the field's *own* dynamics;
  adaptive per-cell threshold vs forgetting term; nonlocal (attention-style) diffusion; field
  capacity (Hopfield-style); sequential interference on the 2D field itself.
- **Consolidation:** graded replay ∝ importance + urgency (continuous, not binary); bridge the
  full rest stack into the graph's `sleep.py` and re-measure across real sequential sessions;
  SOM-style 2D semantic layout preserving more of the fingerprint; full-book ingestion with a
  consolidation rest.
- **Interaction:** trajectory seeding along the blue stroke; graded partial edits (arrow
  re-routing, label-level semantic audit); query-text disambiguation in deterministic draw;
  consolidation-in-the-loop to heal old-vs-new token conflicts; circle-as-memory-event (does
  sealing trigger consolidation?); two inks as two coupled fields (cross-correlation); reading
  the IR back as a field.

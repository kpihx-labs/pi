# memory/field-pocs/ — 24 runnable proofs of the living-field program

> Deterministic, seeded Python scripts; every numerical claim in
> [`../FIELD_SYNTHESIS.md`](../FIELD_SYNTHESIS.md) is printed by one of these.
> `poc_008_llm_enrichment.py` is the sole stochastic brick (needs an LLM key; 4-run range).
> All other scripts are deterministic and network-free.

## Run

```bash
cd memory/field-pocs
for p in poc_*.py; do python3 "$p"; done
```

Requires `numpy` (standard library otherwise). Each script prints `[n] ...` checks and a
`VERDICT:` line.

## Index (phase → note → proof → measured result)

| Script | Phase / note | Proves | Headline measured result |
|---|---|---|---|
| `poc_001_laplacian.py` | 1 / `002` | Laplacian diffusion, stability, forgetting | CFL `h≤2/(8α+β)`; analytic = empirical mode (1,1) `0.9956`; (15,15) `0.7994`; peak `1.0000→0.1862`; forgetting `→0.0237` |
| `poc_002_hebbian.py` | 2 / `003` | Hebbian fixed point, selectivity, stability | `w*=(η/λ)c` `1.0000`; max `1.0` after 5000 steps; within `0.7244` vs cross `0.3617`; S/N `3.2` vs theory `3.0` |
| `poc_003_living_graph.py` | 3 / `004` | Evocation kernel, 3-layer consolidation | precision@3 `0.90` (50 nodes), beats keyword `27/30`; `50→10` concepts, recall `0.90`; paraphrase gap `0.353` vs `0.483` |
| `poc_004_surprise.py` | 4 / `005` | Self-prediction & surprise (Law 3 / Law 4) | regular `0.0171→0.0014` (`−91.9%`); novelty `~47×` (`0.0659`); re-adaptation `−97.9%`; noise `~0.0472` |
| `poc_005_cortices.py` | 5 / `006` | Cross-modal bundles, evocation → production | motor `0→3.7182`; V→A `0.15→0.5917`; "baby says papa" `8.4198` = `4.06×` baseline |
| `poc_006_union.py` | 6 / `007` | Five bricks coherent on one stream | retrieval `5/6`, surprise `2.6×`, binding `9.1×`, `24→6` (`75%`); field = superficial, graph = history |
| `poc_007_realdata.py` | 7 / `008` | Bricks on real session data | retrieval `5/5`, binding `3.8×`, `56→16` (`71%`), topic-shift `1.5×` |
| `poc_008_llm_enrichment.py` | 8 / `009` | LLM canonicalization of paraphrases | precision@1 `0.40 → 0.50–0.70`; gain `+0.10..+0.30` across 4 runs (stochastic; needs LLM key) |
| `poc_009_snap.py` | 9 / `010` | Sequential interference & consolidating rest | plain `0.0478`; rest `0.9119` (`19×`) acquisition `1.0000`; SNAP `0.2066 / 0.2014` |
| `poc_010_capacity.py` | 10 / `011` | Capacity scaling N=2..30 | plain capacity `N=2` (mean `0.025` at N=30); rest flat `0.83±0.01`, oldest `0.827` |
| `poc_011_importance.py` | 11 / `012` | Selective replay by importance | important `0.830 = full 0.830`; trivia `0.117 = none`; cost `3120→1680` (`0.54×`) |
| `poc_012_urgency.py` | 12 / `013` | Urgency as dynamic second axis | urgent `0.008→0.535` (`63.7×`), important intact `0.829`; monotone protection window `0.008→0.041→0.596` |
| `poc_013_hierarchical.py` | 13 / `014` | Attention-by-error hierarchical convergence | attention `0.0473` vs random `0.1227` = `2.59×`; plateau halt; anchoring required |
| `poc_014_interactive.py` | 14 / `015` | Cut detection & interactive re-focus | surprise `5.6×`; re-focus `0.1788` beats no-replan `0.3296` (`1.8×`); old tokens resist |
| `poc_015_symbolic.py` | 15 / `016` | Symbolic tokens = Schematic IR draw loop | complete 4-box/3-arrow graph in 7 useful tokens, 0 waste; random wastes `9/40` |
| `poc_016_evoked.py` | 16 / `017` | KNOW → EVOKE → DRAW | inode `3/4`, convolution `2/3` neighbors; analogies beat random; 9 tokens, 0 invalid |
| `poc_017_symbolic_refocus.py` | 17 / `018` | Interactive symbolic re-focusing | cut seen `0→3`; exact re-plan in 4 tokens, error `0` vs no-replan `3` |
| `poc_018_witness.py` | 18 / `019` | Self-aware Witness: LOOK → REPAIR → RE-LOOK | `0.75` (2 issues) → `nudge + remove-arrow` → `1.00` clean → narrated |
| `poc_019_per_token.py` | 19 / `020` | Witness IN the loop (per-token awareness) | `(1,0)` at token 3; 1 total defect vs 3 post-hoc; source-only repair |
| `poc_020_semantic_witness.py` | 22 / `023` | Semantic audit of drawn meaning | spatial `1.0` blind to `inode→permissions`; semantic flags + removes only unknown relation |
| `poc_021_field_interface.py` | 26 / `027` | The field as the visible interface | energy `0→85.6` (`+21.4`/entity); alive in silence `85.6→84.0`; surprise `34.3×`; 24×24 render |
| `poc_022_two_inks.py` | 27 / `028` | Human blue + agent red, one memory | blue `+17.1`, red `+17.1`; blue survives heartbeat; blue region `13.10` = red `13.10` |
| `poc_023_semantic_seeding.py` | 28 / `029` | Every act seeds a semantic field position | lexical `corr −0.06` vs MiMo-semantic `−0.31`; family `2.2` vs cross `3.6` |
| `poc_024_real_book.py` | 30 / `030` | Real book ingestion → memory → drawing | 166 words → 13 fragments, 13 nodes, field `0→51.5`, `3/3` on-topic, 4 boxes |

Phases 20–25, 29 (engine E2E, voice round-trip, graded edits, full session, mini-article) are
validated by the prototype in [`../../vision/o-prototype/`](../../vision/o-prototype/README.md)
and synthesized in [`../FIELD_SYNTHESIS.md`](../FIELD_SYNTHESIS.md).

# O — Testing

O is proven at every layer. `make check` runs all of it.

## Engine (pytest + ruff)

| File | Proves |
|------|--------|
| `tests/test_ir.py` | Four IR layers, blue/red inks, referential integrity, cascade removal, discursive + motor layers |
| `tests/test_seal.py` | live→sealed→live, write blocked without circle, inside-circle-only, double-seal rejected |
| `tests/test_witness.py` | overlap detection + repair, orphan-relation removal, overflow resize, perfect-plane score 1.0, blue/red may cross |
| `tests/test_conscious_field.py` | Laplacian diffusion, forgetting, Hebbian weights with stability cap, prediction/surprise, dream, render |
| `tests/test_conscious_graph.py` | embeddings, evocation ranking, aging, diffusion to deep, compression into concepts, restore roundtrip |
| `tests/test_conscious_sleep_cortex.py` | rest cycle, cross-modal propagation, bundle strengthening, cortex surprise |
| `tests/test_agent_tools.py` | read in live, write blocked/sealed/inside/outside, agent answers, fs projection, seal cycle, witness report |
| `tests/test_ws.py` | real uvicorn server: health, handshake, voice roundtrip, seal cycle, ping/pong, unknown-type error |

## Surface (bun + typecheck)

| File | Proves |
|------|--------|
| `src/canvas/seal-gesture.test.ts` | closed-gesture recognition (loops yes, open strokes no), bounds, decimation |

## End-to-end (chrome-agent / CDP)

The E2E proof drives a real Chrome against the real stack:

1. **Boot** — sheet canvas full-screen, zero chrome, dark living background.
2. **WebSocket** — `session.start` in <15ms through the vite proxy.
3. **Voice → schema** — `voice.final` "explique moi ce qu'est un inode" →
   the agent draws 7 red boxes (Inode, Permissions rwx, Pointeurs vers les
   blocs...) + 3 arrows, speaks a narration, and the Witness reports:
   *"J'ai regardé ce que j'ai dessiné. J'ai vu 7 problème(s) 7 overflow.
   J'ai appliqué 7 réparation(s). Le score de qualité visuelle est de 1.00."*
   (the boxes were resized so labels no longer overflow — visible in bounds).
4. **Circle gesture** — synthetic pointer loop on the canvas → `phase: sealed`.
5. **Seal discipline** — write request in live → honest refusal; write request
   sealed+inside → file really written on disk; outside the circle → blocked.
6. **Projection** — "liste les fichiers du dossier" → 10 directory boxes with
   📁 icons + part_of relations on the plane, narration with counts.
7. **Living memory** — `conscious.tick` reports field energy, surprise and the
   growing graph (nodes/edges/layers) — the background of the sheet IS the field.

# vision/o-prototype/ — the O shared-plane prototype

> Clean prototype of the **O protocol**: an infinite zero-chrome sheet, two inks (blue = human,
> red = agent), voice-first interaction, circle-as-seal consent gate, the Witness self-audit,
> and the Conscious living memory field. Protocol synthesis:
> [`../../foundations/o-protocol.md`](../../foundations/o-protocol.md); field evidence:
> [`../../memory/FIELD_SYNTHESIS.md`](../../memory/FIELD_SYNTHESIS.md).
> All personal paths have been replaced by generic `$O_PROTOTYPE` / `127.0.0.1` references;
> no virtualenvs, `node_modules`, caches or legacy directories are included.

## Layout

```text
o-prototype/
├── CONTRACT.md          # source of truth for transports, payloads, IDs, port conventions
├── docs/
│   ├── ARCHITECTURE.md  # three bodies: surface, engine, protocol; four IR layers; data flow
│   └── TESTING.md       # engine pytest + ruff, surface bun tests, browser E2E proof
├── schemas/
│   └── schematic.ir.v1.json   # canonical JSON Schema (session/semantic/discursive/motor)
├── engine/              # FastAPI + WebSocket runtime (uv package `o-engine`)
│   ├── pyproject.toml
│   ├── src/o_engine/
│   │   ├── ir.py        # Schematic IR v1: entities, relations, utterances, invariants
│   │   ├── seal.py      # SealGate: live/sealed + inside-circle write check
│   │   ├── witness.py   # visual consciousness: audit → repair → score → narrative
│   │   ├── agent.py     # orchestrator: understand → act → witness → remember
│   │   ├── llm.py       # OpenAI-compatible structured-intent / canonicalization adapter
│   │   ├── tools/       # fs.list/read (live), fs.write/shell.run (sealed)
│   │   ├── conscious/   # field.py, graph.py, sleep.py, cortex.py
│   │   └── main.py      # FastAPI + WebSocket + 2 s conscious heartbeat
│   └── tests/           # 12 pytest modules (IR, seal, witness, conscious ×3,
│                        # agent/tools, ws, knowledge_ws, youtube_live, edits_ws)
└── surface/             # Vite + TypeScript tactile canvas (package `o-surface`)
    └── src/
        ├── main.ts, styles.css, types.ts
        ├── canvas/      # plane.ts, seal-gesture.ts, seal-gesture.test.ts
        ├── voice/ports.ts
        └── ws/client.ts
```

## Quick start (from `o-prototype/`)

```bash
cd engine && uv sync && cd ..
cd surface && bun install && cd ..
make check   # or: (cd engine && uv run pytest -q && ruff check src tests) \
             #     && (cd surface && bun run typecheck && bun test)
```

Run engine and surface:

```bash
cd engine && uv run uvicorn o_engine.main:app --host 127.0.0.1 --port 8100
cd surface && bun run dev --port 5180
```

Open `http://127.0.0.1:5180`: draw, speak (`voice.final`), circle to seal, watch the living
field. Set `O_LLM_API_KEY` for LLM mode (structured intents, semantic fingerprints, richer
pedagogical schematics); without it, deterministic mode keeps every capability working.

## Protocol invariants (enforced by tests)

- **Four IR layers**: session, semantic (blue/red inks), discursive, motor.
- **Seal gate**: no executor side effect until `phase == sealed` **AND** the action point is
  inside the circle bounds; `unseal` returns to `live`.
- **Witness**: overlaps, orphan arrows, orientation and label overflow are audited and repaired
  before delivery; the semantic witness checks relations against ingested memory.
- **Living memory**: Laplacian diffusion, Hebbian plasticity with stability cap, prediction and
  surprise, three-layer graph with importance/urgency aging and compression, cross-modal
  cortices, rest consolidation, `conscious.tick` heartbeat rendered as the sheet's background.
- **Protocol-level learning**: `knowledge.ingest`, `book.ingest`, `entity.move`,
  `entity.relabel` — ingest → evoke → draw (per-token audited) → adjust → narrate.

Measured result at synthesis: 72 engine pytest tests + 27 doctests + ruff clean, plus browser
E2E of the complete session (`../../memory/FIELD_SYNTHESIS.md`).

## License

Part of `π`, licensed under **BUSL-1.1** (see `../../LICENSE`).

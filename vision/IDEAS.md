# vision/: ideas

> The pole that answers: *how to show it live, in the same clock as the voice.*
> Status: design pole. **This directory owns the clock contract and the research;
> it is not a second shipped implementation.**

---

## Do not duplicate: the visual pole owns a contract, not a product

The first live prototype attempt was a separate shipped product built ahead of
π's core laws. It is **retired**; its durable engineering findings (four-layer
Scene IR, two-clock split, thin one-call hot path, honest post-mortem) are
synthesized in [RESEARCH.md](RESEARCH.md). No separate product survives.

| Layer | Role | Who writes it |
|---|---|---|
| **Scene IR** | the machine-readable state of the lesson: what exists (axes, curves, regions), what is in focus, what must stay true, and when the voice should stress each part | LLM / pedagogy, as patches |
| **Discourse bindings** | "this word means highlight that" | the Conductor |
| **Live Motor** | always-on motion between ideas | the engine only |

```text
  slow  (semantic, ~1-5 Hz)   Scene IR + patches on interrupt
                                       |
                                       v
  fast  (motion, ~60 Hz)      interpolation, pointer, camera, idle motion
                                       ^
  clock (the Conductor)       ONE timeline: phonemes <-> beats <-> subtitles
```

The architecture bet: **"slow semantics + fast motor + one Conductor clock"**,
with the explicit refusal of closing the loop through a pixel-video model. Manim
is export polish, deliberately *not* in the live dialogue loop.

**This is the same two-clock split that the whole of π needs**, and it is now
owned here as a data contract rather than as an application.

---

## The law, applied to the visual pole (KπX, 2026-10-18, `../IDEAS.md` section 0)

π is 100% stream, 100% live. For this pole that means four things:

| Consequence | Detail |
|---|---|
| **Motion is the fast clock** | something moves at all times, on its own clock, never awaiting semantics |
| **Semantics is the slow clock** | a patch may arrive late; motion never waits for it |
| **The renderer never decides** | it accepts or refuses a patch, cheaply. Whether to show is the arbiter's call |
| **One clock binds the modalities** | voice, beats and subtitles share one timeline, so a visual and a sentence stay one event |

**What this directory owns is the clock contract**: a data contract rather than a renderer, so a
live visual can attach to a live voice with no batch step in between.

---

## The second law, in this pole: the visual decision is learned and corrected (KπX, 2026-10-19)

**No constant, no threshold, no hand-set value in any decision path, in any pole of π. Ever.** The
visual pole is exposed here more than the others, because motion tempts you into a drawer of numbers:
a fade duration, a hold time, a minimum on-screen time, a "relevant enough to show" score, a rate of
patches per second. Each one is a decision about his attention taken by a developer.

**The direction is not data science.** Classic practice builds an animation library, tunes it, ships
it. π does the opposite: **a model with good bases, alive and human**, imperfect by construction,
corrected **one case at a time**, in place, from use. A visual that came too late, or that no one
needed, is a labelled case, not a styling opinion.

| | Classic pipeline | π |
|---|---|---|
| where the truth comes from | a curated dataset, beforehand | the stream, in place |
| the imperfections | hidden until deployment | assumed, corrected as they appear |
| a correction | new dataset, new run, new deploy | one labelled case, obeyed now, absorbed into the weights |
| afterwards | unknown | **the error does not come back** |

**The paradigm, in his words (KπX, 2026-10-19): human models.** We aim at no score. We preach by
demonstration, meaning the ability to show a model that is not perfect but fallible, and that learns.
This holds for every sub-model: each one must at least learn. The stance is counter-current on
purpose: refusing the current binary world's habit of spending its time on training first, then
inference.

**Open, and deliberately not decided: the form of a correction.** How KπX says "that came too late",
"nothing was needed here", "wrong figure for this sentence", and how that case is written down, is a
question to think through before anything is fixed. The clock contract is untouched by it: the
renderer still accepts or refuses a patch cheaply, the Conductor still owns one timeline, and the
learned half owns "show it now" and "do not show it".

---

## The O protocol: shared plane, two inks, circle-as-seal

The visual pole is also the home of **O**, the shared-plane co-creation protocol synthesized in
[`../foundations/o-protocol.md`](../foundations/o-protocol.md) and implemented as a clean
prototype in [`o-prototype/`](o-prototype/README.md). O answers *how human and agent coexist on
one surface*; the clock contract above answers *how that surface stays live with the voice*:

| O principle | Architectural consequence in π |
|---|---|
| **Infinite zero-chrome sheet**, breathing living background | no menus, toolbars or message stack; the surface is the state, and the background is the living memory field (`../foundations/conscious-field.md`) |
| **Two inks**: blue = human, red = agent | provenance is visual and permanent; trust by color; both inks seed the *same* field (`poc_022_two_inks.py`) |
| **Voice-first**, continuous, no wake word; text is ephemeral subtitle or rare exception | the vocal pole drives the plane; the Conductor binds speech to IR patches (`../voice/IDEAS.md`) |
| **Circle-as-seal** (live → sealed → live) | consent is an explicit gestural boundary: read tools in `live`, write/execute tools only *inside the circle* in `sealed`; voice never seals alone; always undoable (`../agentic/IDEAS.md`) |
| **The agent watches itself draw** (Witness: look → repair → re-look → narrate) | architectural self-audit, per-token in the loop; Law 3 and Law 4 made visible (`../self-model/IDEAS.md`) |
| **Schematic IR v1** (session · semantic · discursive · motor layers) | the typed canonical state between human, agent and renderer; everything mutates the IR, the IR alone drives the sheet |

`o-prototype/` carries the runnable engine/surface/schema/CONTRACT/docs of this protocol, with
personal paths sanitized and no virtualenvs or build artifacts.

### Presence on the shared plane (three layers, five layout modes)

Presence is **not** decoration on top of lessons. It is the named personality one
talks to, carrying the felt relationship before any diagram exists, between
topics, and on return. It lives on the O shared plane and obeys the same
Conductor clock as speech and Scene IR.

| Layer | What | When |
|---|---|---|
| **0 — Ambient field** | Slow gradients, subtle particles, mood drawn from the living memory field (`../foundations/conscious-field.md`) | Always |
| **1 — Audio-reactive presence** | Soft expressive face / blob, expressions, lip-sync, prosody-driven pulse | Default until a topic needs space |
| **2 — Scene IR field** | Live explanation board: entities, relations, focus, motor motion | Whenever there is a topic to show |

Layers 1 and 2 **share** the screen: presence never yields its soul to a cold
slide deck, and the explanation board never erases who is explaining.

| Mode | Presence | Background | Scene IR |
|---|---|---|---|
| `welcome` | Large, centered | Profile motion | Hidden |
| `dialogue_open` | Large, centered | Full ambient | None yet |
| `lesson_shared` | Small corner or side strip | Dimmed ambient + IR | Primary |
| `lesson_full` | Minimal glow / eyes only | IR full stage | User asked for focus |
| `farewell` | Centered, soft | Slow fade | Optional recap card |

**Retreat, never disappear:** stepping back means smaller and off-center, not
absence. The agent stays *there*. Audio ↔ presence follows the Conductor clock:
speaking drives mouth and subtle body pulse; the user's voice draws the listen
expression; thinking/searching gives idle swirl; clarifying tilts; silence
stays calm with no random speech. IR grows inside the field when a topic is
named and fades back when the user small-talks or asks to stop visuals.

---

## So what belongs here

The **interface between the visual pole and π**, nothing else.

1. **The clock contract.** The Conductor holds one timeline where phonemes, beats and
   subtitles share a clock. π must feed it, not compete with it: the same utterance that
   the vocal pole transcribes is the one that drives the timeline.
2. **A typed port, like every other pole.** `VisualPort`: given a semantic intent and the
   current state, produce Scene IR patches (including two-ink O schematic patches). Providers
   (Live Motor, Manim export, a static figure, the O surface) behind a registry, selected by
   configuration, never hardcoded.
3. **The latency rule applies here too.** Motion is local and fast; semantics may be slow
   and announced. A visual that arrives after the sentence it illustrates is noise, the
   same way a stale narration is noise in opencode-web-stream.
4. **"Show it when it helps."** The vision states it explicitly: it speaks by generating
   real-time animations *in the sentence*, which it may launch **if asked, or if it judges
   it relevant**. That judgement is the arbiter (`../agentic/`), not the renderer. The
   renderer must be able to accept or refuse a patch, cheaply.
5. **Interruption applies to the visual channel too.** If he cuts in, both the voice and
   the motion must yield, and any seal is revocable.
6. **Self-audit before delivery.** No schema is shown that the Witness has not looked at,
   spatially and semantically (`../self-model/IDEAS.md`).

---

## Open questions

- **Who owns the clock?** If the Conductor is authoritative for the voice as well as the
  motion, then π's TTS scheduling and the visual timeline are the same problem, and that
  is a real architectural decision, not a detail.
- **Is a headless visual pole acceptable?** For a backend-first project the answer is
  yes: Scene IR is a data structure. It can be produced, stored and replayed with no
  renderer attached at all, which is exactly the "integrable, not dependent" test.
- **What is the minimal proof?** One spoken sentence and one Scene IR patch that moves on
  the same clock. No styling, no polish.

---

## The third law, in this pole: a model that knows when it does not know (KπX, 2026-10-20)

The guiding line of every model brick of π (`../IDEAS.md`, section 0): not a model that always
runs toward a minimum, but one that says, with each output, whether it knows, hesitates, or does
not know, and which kind of not-knowing it is in.

For the visual pole: a figure shown on an uncertain reading must look uncertain (or not be shown),
and the renderer must be able to say "I have no figure for this" instead of producing a
plausible but wrong one.

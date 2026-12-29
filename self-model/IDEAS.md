# self-model/ — ideas (the fifth pole)

> The pole that answers: *what will I say, hesitate on, or decide — and was my prediction right?*
> Law 4 applied (`../IDEAS.md`). Technical map: [`RESEARCH.md`](RESEARCH.md).

---

## The law, in this pole: predicting oneself

**Laws 1–3 made π live, learned, and honest about what it does not know. Law 4 closes the
loop: π models and predicts its own internal state and behavior on a given input.** Not a
separate "reflection module" that runs after the fact, and not a hand-written self-report: a
genuine prediction of *what this system will answer, where it will hesitate, what it will decide,
what it will draw*, made before the act, compared with the act, and corrected by the mismatch.

```text
   external target  y = f(x)          the usual supervised frame
   self-model       ŷ = f_self(x, state, intent)   what I expect myself to produce
   self-surprise    S = mismatch(ŷ, y_actual)      the learning signal
```

The object of prediction is *internal*, not external: the margin of the ear on this utterance,
the confidence of a belief in memory, the arbiter's lean toward silence, the layout the Witness is
about to score. The surprise is **self-referential**: *"I predicted I would be sure here, and I
was corrected"* is the exact case that updates both the acting model and the self-model.

---

## Why this is not a sixth feature bolted on

The three earlier laws already point here, and the measured history of the field program proves
the mechanism:

| Law | Without self-modeling | With self-modeling |
|---|---|---|
| **1 — 100% stream** | every observation is inference + learning, but the system does not anticipate its own next state | prediction, action, surprise and update are superposed on one clock; the predictor is the world model of the stream |
| **2 — nothing is tuned** | a hand-set confidence or threshold is a place the system cannot learn | self-calibration comes from predicted vs observed behavior, never from a number in a config |
| **3 — knows when it does not know** | doubt is an output, but its calibration is external | doubt is *checked*: the system learns where it systematically over- or under-estimates its own certainty |

Measured ancestors in this repository (`../memory/field-pocs/`):

- **Self-prediction surprise** (`poc_004_surprise.py`): the field predicts its own next state with
  the Laplacian rule — `−91.9%` on regularity, `~47×` on novelty, `−97.9%` after readaptation,
  noise never learned.
- **The Witness** (`poc_018_witness.py`): LOOK (`0.75`, 2 issues) → REPAIR → RE-LOOK (`1.00`)
  → NARRATE. *"The human never receives a schema the agent has not looked at"* is enforcement by
  construction.
- **Per-token awareness** (`poc_019_per_token.py`): audit in the act, not after it — `(1, 0)` at
  token 3, 1 total defect vs 3 post-hoc. **Awareness is when you act, not when you look.**
- **Semantic witness** (`poc_020_semantic_witness.py`): spatial cleanliness at `1.0` is blind to
  a false relation; checking the drawing against what the system *knows* removes only the unknown.
- **Interactive re-focusing** (`poc_014_interactive.py`, `poc_017_symbolic_refocus.py`): a human
  cut is noticed as `5.6×` surprise / `error 0→3`, then re-planned exactly.

---

## The unified World Model: world + human + self

The JePA / AMI architecture (`../IDEAS.md` §World Models, `../RESEARCH.md` §2) predicts future
states in **abstract latent space** through five coupled parts: **Configurator** (arbiter),
**World Model** (predictor), **Cost / Intrinsic Motivation** (surprise, importance, urgency),
**Short-Term Memory** (current situation and predicted trajectory), **Actor** (all four other
poles). π extends it in one decisive way:

> **The latent state contains the world, the human, and π itself — on the same live stream,
> with no train/inference split.**

| What is predicted | Where it lives today | Self-referential signal |
|---|---|---|
| The world / the sheet's evolution | living field + graph (`memory/`) | prediction error on the next state |
| The human (what he will say, need, accept, cut) | arbiter + biometrics (`agentic/`, `voice/`) | surprise on cuts, corrections, refusals |
| **π itself** (what it will answer, hesitate on, decide, draw) | `self-model/` + Witness + arbiter | difference between predicted and actual internal state / output |

A self-model that is frozen after training is a chatbox with a mirror. Law 1 forbids the split:
the self-predictor updates on the fast clock (state, margin, confidence of the current decision)
and is refined on the slow clock (bias of the predictor across many corrections), never blocking
the reaction window. Law 2 forbids hand-set calibration constants: self-calibration is learned
from the history of `(self-prediction, actual behavior, correction)` triples.

---

## The Witness as architectural self-audit

The Witness is the operational form of the self-model in the visual pole, and the template for
every other pole:

1. **Before**: predict the act and its quality (what boxes, what score, what doubt).
2. **During**: per-token audit — repair at the source, never let a defect propagate.
3. **After**: spatial audit (overlap, orphan, orientation, overflow) **and** semantic audit
   (every relation against known memory) before delivery.
4. **Report**: narrate honestly what was seen, repaired and remains uncertain.

Generalized: the arbiter should be able to say *"I expected to stay silent here, but my margin
was misleading"*; the ear *"I predicted a voicing decision, then the tail contradicted it"*;
memory *"I expected this belief to be stable, then the human corrected it"*. Self-audit is not
narration added to an answer; it is a control loop that changes the next decision.

---

## Research questions (measurable, not yet decided)

1. **Self-prediction target**: predict the *distribution* of π's next output (candidate set +
   confidence + hesitation) rather than one point answer. What is the minimal sufficient
   self-state for a useful prediction?
2. **Self-surprise calibration**: compare predicted confidence with actual correction rate across
   a recorded stream. A lawful brick's doubt must be honest (`../IDEAS.md` Law 3.5) — what
   learning rule drives predicted confidence to match observed accuracy without a hand-set gain?
3. **Self-model of the arbiter**: predict "speak / silence / ask" before the arbiter decides, and
   measure surprise on atlas-style failures (`Hey Pavel…` address `0.24`; `Stop stop assistant
   stop talking` still producing a sentence). Can self-surprise catch those *before* delivery?
4. **Two-clock self-update**: fast state correction inside the reaction window, slow predictor
   refinement that never blocks it — measure both latency and calibration drift.
5. **Self-model vs OSTRAL reject memory**: OSTRAL stores illegal constructions as anti-skills
   (`../foundations/ostral-hrm.md`). Is self-referential surprise the general learning rule
   behind keep/reject episodes?
6. **Consciousness claim, stated carefully**: Attention Schema Theory (Graziano) says an
   internal schematic of one's own attention is what a system can report as experience.
   Active Inference (Friston) derives perception/action/learning from minimizing prediction
   error; Self-Modeling (Schmidhuber, Lipson) makes the system's own behavior the compressed
   prediction target. π's position: **a system that predicts, audits and corrects itself is a
   functional self-model — nothing more is claimed.**

---

## Relationship to the other poles

| Pole | What it owns | Boundary with self-model |
|---|---|---|
| `voice/` | ear margin, voicing gate, mouth stoppability | self-prediction of the ear's decision and the mouth's hesitation |
| `memory/` | field self-prediction, belief confidence, Witness POCs | supplies the first measured self-surprise signals and the semantic reference for audit |
| `agentic/` | arbiter, independent veto, silence by default | self-audit of "should I act / stay silent", independent of the router that proposed the act |
| `vision/` | clock contract, circle-seal, two inks | Witness is the visual self-model; the circle is the human's consent boundary, never self-granted |

See [`RESEARCH.md`](RESEARCH.md) for the literature map and exact POC links.

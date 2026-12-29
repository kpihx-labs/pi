"""MiMo LLM adapter — the agent's language cortex.

Turns speech and plane state into schematic actions through the OpenCode Go
gateway (``https://opencode.ai/zen/go/v1``, model ``mimo-v2.5`` — native
vision + text + reasoning). The adapter is a thin OpenAI-compatible client:

- **understand(text, context)** — free-form utterance → structured intent JSON
  (what the human wants, what to draw, whether to speak, whether to act).
- **suggest_drawing(goal, entities)** — propose concrete red-ink schematic
  actions (boxes, arrows, labels) on the plane.
- **speak(text)** — natural spoken reply.

When no API key is present (``O_LLM_API_KEY`` unset), the adapter degrades to
``available=False`` and the agent runs its deterministic planner — every O
capability still works, the intelligence is just procedural.

Security note: the key is read from the environment only, never from the
repository, never logged, never echoed.

Example (deterministic mode):

    >>> a = LLMAdapter(api_key=None)
    >>> a.available
    False
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

OPENCODE_GO_BASE = "https://opencode.ai/zen/go/v1"
DEFAULT_MODEL = "mimo-v2.5"


class LLMUnavailable(RuntimeError):
    """Raised when an LLM call is attempted without a configured key."""


class LLMAdapter:
    """OpenAI-compatible client for MiMo models on the OpenCode Go gateway."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = OPENCODE_GO_BASE,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("O_LLM_API_KEY")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.available = bool(self.api_key)

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 800,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """One chat completion against the gateway.

        Args:
            messages: OpenAI-style message list.
            max_tokens: Output budget (must leave room for reasoning).
            temperature: Sampling temperature.
            json_mode: Ask the model for strict JSON output.

        Returns:
            ``{"text": str, "reasoning": str, "usage": dict, "model": str}``.

        Raises:
            LLMUnavailable: when no key is configured.
            httpx.HTTPError: on transport or gateway errors.
        """
        if not self.available:
            raise LLMUnavailable("no O_LLM_API_KEY configured — LLM adapter unavailable")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        choice = data["choices"][0]
        message = choice.get("message", {})
        return {
            "text": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "usage": data.get("usage", {}),
            "model": data.get("model", self.model),
        }

    # ------------------------------------------------------------ understanding
    def understand(self, utterance: str, plane_context: str) -> dict[str, Any]:
        """Interpret a free-form utterance into a structured intent.

        Args:
            utterance: What the human said.
            plane_context: Compact description of the current plane state.

        Returns:
            A JSON dict with keys: ``action`` (speak/draw/project/tool/ask),
            ``goal``, ``draw`` (list of drawing intents), ``reply``.

        Raises:
            LLMUnavailable: deterministic mode.
        """
        if not self.available:
            raise LLMUnavailable("deterministic mode — no LLM")
        system = (
            "Tu es l'agent de O, un plan partagé infini où l'humain dessine en bleu et l'agent en rouge. "
            "Ton travail : comprendre l'intention de l'humain et la traduire en actions schématiques précises. "
            "QUAND l'humain demande un schéma (dessine, explique, montre), tu DESSINES : des boîtes pour les concepts "
            "et des flèches (kind=arrow avec source_id et target_id pointant vers les id des boîtes déjà listées) "
            "pour les relations. Les ids que tu inventes doivent être uniques (ex: 'ent_1', 'ent_2'). "
            "Réponds UNIQUEMENT en JSON avec cette structure : "
            '{"action": "speak|draw|project|tool|ask", "goal": "<but bref>", '
            '"draw": [{"id": "ent_1", "kind": "box|arrow|label", "text": "...", "x": 0, "y": 0, "w": 200, "h": 70, '
            '"source_id": "<id si arrow>", "target_id": "<id si arrow>"}], '
            '"reply": "<phrase courte à dire à l\'humain>"}'
        )
        user = f"Plan actuel:\n{plane_context}\n\nCe que dit l'humain: {utterance}"
        result = self.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=900,
            json_mode=True,
        )
        text = result["text"]
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"action": "ask", "goal": utterance, "draw": [], "reply": "Je n'ai pas compris. Peux-tu reformuler ?"}

    # ------------------------------------------------------------ canonicalization
    def canonicalize(self, text: str, timeout: float = 45.0) -> str | None:
        """Extract the compact semantic essence of a concept (Phase 21).

        The semantic-enrichment hook: instead of fingerprinting the raw
        concept text (lexical n-grams), the LLM produces a short canonical
        keyword form ("inode, métadonnées, fichier") whose fingerprint
        captures MEANING. This fixes the weak lexical analogies observed in
        Phase 20 (e.g. "filtre" as a neighbor of "inode").

        Args:
            text: The concept content to canonicalize.
            timeout: HTTP timeout in seconds.

        Returns:
            The canonical keyword string, or ``None`` on any failure
            (graceful degradation — the engine falls back to the raw text).

        >>> a = LLMAdapter(api_key=None)
        >>> a.canonicalize("un inode stocke les métadonnées")  # no key -> None
        """
        if not self.available:
            return None
        prompt = (
            "Extrais la forme canonique sémantique compacte de ce texte : "
            "3 à 5 termes-clés séparés par des virgules, sans ponctuation "
            "superflue, en français. Réponds UNIQUEMENT avec les termes.\n"
            f"Texte: {text[:300]}"
        )
        try:
            result = self.chat(
                [
                    {"role": "system", "content": "Tu réponds uniquement avec des termes-clés séparés par des virgules."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=80,
                temperature=0.2,
            )
            out = result["text"].strip()
            return out if out else None
        except Exception:  # noqa: BLE001 — degradation is the contract
            return None

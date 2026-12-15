"""Rewrite the knowledge base from one review's observations."""

from dataclasses import dataclass, replace
from typing import Protocol

from nima import chat
from nima.chat import ChatSettings, InvalidAnswer

# Like the review and orchestrator. A whole rewrite can approach this limit:
# the live run's 144 learned lines took 25.7k characters, about 6,400 tokens.
RECONCILE_MAX_TOKENS = 8192

RECONCILE_INSTRUCTIONS = """\
You maintain the knowledge base of an agent that plays a video game. It records what the agent
has learned in play. You get the game facts and rules, the knowledge base and the lines a review
learned from one attempt. Each line says what was seen that supports it and may confirm or
correct a claim in the knowledge base. Never copy the game facts or rules into it.

Write the whole knowledge base again in Markdown under ## headings by subject.
- Fold any "## Unreconciled observations" section into the relevant subjects. Merge repeats.
- Combine facts that together show something neither shows alone. Mark the result as an
  inference and name the facts it rests on.
- Resolve contradictions by weighing what the observations on each side show. Give no weight
  to recency alone. Keep unresolved questions open and say what each side shows.
- Wherever an interpretation could be wrong, keep the observation behind it too.
- Cite the attempts behind every substantive claim as "(attempt N)". Never invent a number.
- Drop a fact only when a later observation shows it wrong. Leave out what held only for one
  visit, such as a floor's layout, positions or which moves were blocked. There is no size limit.

Then answer with a JSON object of these fields:
- knowledge: the whole knowledge base."""

RECONCILE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["knowledge"],
    "properties": {"knowledge": {"type": "string"}},
}


@dataclass(frozen=True)
class ReconcileInput:
    """The knowledge available to a review and what it learned in one attempt."""

    facts: str
    rules: str
    knowledge: str
    learned: tuple[str, ...]
    attempt: int | None


class Reconciler(Protocol):
    last_response: dict | None

    def reconcile(self, input: ReconcileInput) -> str:
        """Return the whole knowledge base or raise if the request or answer fails."""
        ...


def _render(input: ReconcileInput) -> str:
    attempt = "" if input.attempt is None else f" in attempt {input.attempt}"
    lines = "\n".join(f"- {line}" for line in input.learned)
    parts = [input.facts.strip(), input.rules.strip(),
             f"# Knowledge base\n{input.knowledge.strip() or '(empty)'}",
             f"# Learned{attempt}\n{lines}"]
    return "\n\n".join(part for part in parts if part)


class ChatReconciler:
    """Request one complete rewrite through the chat endpoint."""

    def __init__(self, settings: ChatSettings) -> None:
        self._settings = replace(settings, max_tokens=RECONCILE_MAX_TOKENS)
        self._api_key = chat.api_key(settings)
        self.last_response: dict | None = None

    def reconcile(self, input: ReconcileInput) -> str:
        self.last_response = None
        content = [{"type": "text", "text": _render(input)}]
        self.last_response = chat.post(self._settings, self._api_key,
                                       chat.conversation(RECONCILE_INSTRUCTIONS, content),
                                       RECONCILE_SCHEMA)
        answer = chat.decode(self.last_response, self._settings.name)
        if not isinstance(answer, dict):
            raise InvalidAnswer("expected a JSON object")
        if answer.keys() != {"knowledge"}:
            raise InvalidAnswer("expected only the knowledge field")
        knowledge = answer["knowledge"]
        if not isinstance(knowledge, str) or not knowledge.strip():
            raise InvalidAnswer("knowledge must be a non-empty string")
        return knowledge.strip()

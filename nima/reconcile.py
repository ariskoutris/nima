"""Rewrite the memory from one review's learned lines."""

from dataclasses import dataclass, replace
from typing import Protocol

from nima import chat
from nima.chat import ChatSettings, InvalidAnswer

# A whole rewrite grows with memory: task list runs reached 27k characters, about 7,000
# tokens, by attempt 36, and another model's rewrites passed 8,192 tokens at 32k.
RECONCILE_MAX_TOKENS = 16384
# Across 393 reconciles of past runs, a valid rewrite kept at least 67% of the memory. On
# 2026-12-16 a model twice answered a few characters for memories of 8k and 15k characters
# with no error.
MIN_KEPT_SHARE = 0.5
# A short memory may rightly shrink further. Unreconciled lines don't count toward either
# length: merging their near-duplicates may rightly leave little of them.
GUARDED_LENGTH = 2000
UNRECONCILED_HEADING = "## Unreconciled lines"

RECONCILE_PROMPT = """\
You maintain the memory of an agent that plays a video game: what it has learned in play. You
get the game instructions, the memory and the lines a review learned from one attempt. Each
line says what was seen that supports it and may confirm or correct a claim in the memory.
Never copy the game instructions into it.

Write the whole memory again in Markdown under ## headings by subject.
- Fold any "## Unreconciled lines" section into the relevant subjects. Merge repeats.
- Combine claims that together show something neither shows alone. Mark the result as an
  inference and name the claims it rests on.
- Resolve contradictions by weighing what the observations on each side show. Give no weight
  to recency alone. Keep unresolved questions open and say what each side shows.
- Wherever an interpretation could be wrong, keep the observation behind it too.
- Cite the attempts behind every substantive claim as "(attempt N)". Never invent a number.
- Drop a claim only when a later observation shows it wrong. Leave out what held only for one
  visit, such as a floor's layout, positions or which moves were blocked. There is no size limit.

Then answer with a JSON object of these fields:
- memory: the whole memory."""

RECONCILE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["memory"],
    "properties": {"memory": {"type": "string"}},
}


@dataclass(frozen=True)
class ReconcileInput:
    """The memory with the game instructions, and what a review learned in one attempt."""

    game_instructions: str
    memory: str
    learned: tuple[str, ...]
    attempt: int | None
    rejected: str = ""  # why the model's last answer to this input was rejected; "" for none


class Reconciler(Protocol):
    last_response: dict | None

    def reconcile(self, input: ReconcileInput) -> str:
        """Return the whole memory or raise if the request or answer fails, including a
        rewrite shorter than MIN_KEPT_SHARE of a memory of GUARDED_LENGTH characters or more,
        not counting its unreconciled lines."""
        ...


def _render(input: ReconcileInput) -> str:
    attempt = "" if input.attempt is None else f" in attempt {input.attempt}"
    lines = "\n".join(f"- {line}" for line in input.learned)
    parts = [input.game_instructions.strip(),
             f"# Memory\n{input.memory.strip() or '(empty)'}",
             f"# Learned{attempt}\n{lines}"]
    if input.rejected:
        parts.append(f"Your last answer was rejected. {input.rejected}\nAnswer again.")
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
                                       chat.conversation(RECONCILE_PROMPT, content),
                                       RECONCILE_SCHEMA)
        answer = chat.decode(self.last_response, self._settings.name)
        if not isinstance(answer, dict):
            raise InvalidAnswer("expected a JSON object")
        if answer.keys() != {"memory"}:
            raise InvalidAnswer("expected only the memory field")
        memory = answer["memory"]
        if not isinstance(memory, str) or not memory.strip():
            raise InvalidAnswer("memory must be a non-empty string")
        kept, before = len(memory.strip()), len(_reconciled(input.memory).strip())
        if before >= GUARDED_LENGTH and kept < MIN_KEPT_SHARE * before:
            raise InvalidAnswer(f"the rewrite kept {kept} of {before} characters of the memory")
        return memory.strip()


def _reconciled(memory: str) -> str:
    """The memory without its unreconciled lines."""
    kept, unreconciled = [], False
    for line in memory.splitlines():
        if line.startswith(("# ", "## ")):
            unreconciled = line.strip() == UNRECONCILED_HEADING
        if not unreconciled:
            kept.append(line)
    return "\n".join(kept)

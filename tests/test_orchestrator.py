"""Test task history, the orchestrator's view of play and its chat exchange."""

import io
import json
from dataclasses import replace

import pytest
from fakes import FRAME, ScriptedOrchestrator

from nima import chat
from nima.attempt import Attempt
from nima.orchestrator import (
    GUIDANCE_LENGTH,
    ORCHESTRATOR_MAX_TOKENS,
    RECENT_ATTEMPTS,
    REJECTION_SHOWN,
    ChatOrchestrator,
    Choice,
    NewTask,
    OrchestratorError,
    OrchestratorInput,
    Played,
    Task,
    TaskList,
    first_sentence,
    orchestrate,
    parse,
    render,
)
from nima.session import Character, GameState, Observation

SETTINGS = chat.ChatSettings("http://endpoint/v1/chat/completions", "vendor/model", "TEST_KEY")
STATE = GameState((10, 20), None, "east", (Character("Guard", (13, 20), "west"),))
SCREEN = Observation(FRAME, "screen.png", STATE)
INPUT = OrchestratorInput((Task(1, "Find the gate"), Task(3, "Visit the inn")), "", "", SCREEN)
ANSWER = {"reasoning": " Why. ", "next": " task 3 ", "new": " ", "guidance": " West. "}


def test_edit_starts_a_fresh_command_and_removal_preserves_ids() -> None:
    tasks = TaskList((" Find the gate ",))
    assert tasks.give(" Find the gate ") == Task(2, "Find the gate")
    attempt = Attempt(1, "Find the gate", "limit", None, 4, 5, None, 2.0, None)
    played = Played(attempt, "Found the gate.")
    assert tasks.record(1, played) == Task(1, "Find the gate", (played,))
    assert tasks.task(1).progress() == "Found the gate."
    assert tasks.apply(Choice("", 1, "")) == 1
    assert tasks.edit(1, " Enter the gate ") == Task(1, "Enter the gate")
    assert tasks.task(1).progress() is None
    assert tasks.remove(2) == Task(2, "Find the gate")
    assert tasks.apply(Choice("", NewTask("Find the gate"), "")) == 3
    assert tasks.apply(Choice("", NewTask("Find the gate"), "")) == 4
    assert tasks.apply(Choice("", None, "")) is None
    assert tasks.tasks == (Task(1, "Enter the gate"), Task(3, "Find the gate"),
                           Task(4, "Find the gate"))


def test_invalid_task_changes_leave_the_list_intact() -> None:
    tasks = TaskList(("Wait",))
    with pytest.raises(ValueError, match="empty"):
        tasks.give(" ")
    with pytest.raises(ValueError, match="empty"):
        tasks.edit(1, "")
    with pytest.raises(ValueError, match="unknown"):
        tasks.task(2)
    with pytest.raises(ValueError, match="unknown"):
        tasks.apply(Choice("", 2, ""))
    assert tasks.give("Wait") == Task(2, "Wait")
    assert tasks.tasks == (Task(1, "Wait"), Task(2, "Wait"))


def test_progress_skips_attempts_without_reviews() -> None:
    tasks = TaskList(("Wait",))
    attempt = Attempt(1, "Wait", "limit", None, 2, 3, None, 1.0, None)
    tasks.record(1, Played(attempt, "Morning."))
    tasks.record(1, Played(replace(attempt, number=2), "Evening."))
    interrupted = replace(attempt, number=3, ended="interrupted")
    task = tasks.record(1, Played(interrupted, None))
    assert task.progress() == "Evening."
    text = render(replace(INPUT, tasks=tasks.tasks))
    assert "Evening." in text.split("# Recent attempts")[0]
    assert "Attempt 3 (latest), task 1: was interrupted after 2 actions. no review" in text


def test_before_play_and_after_rejection() -> None:
    text = render(replace(INPUT, rejected="Missing new."))
    assert text.startswith("# Task list\n\nTask 1: Find the gate\nNot attempted yet.")
    assert "Task 3: Visit the inn\nNot attempted yet." in text
    assert "No attempt has been played yet." in text
    assert "# Current screen\n\nplayer position (10, 20) pixels, facing east" in text
    assert "- Guard: 3 right, facing west" in text
    assert text.endswith("Your last answer was rejected. Missing new.\nAnswer again.")


@pytest.mark.parametrize("outcome", ["complete", "stuck", "invalid"])
def test_task_lines_show_endings_and_only_the_latest_progress(outcome: str) -> None:
    tasks = TaskList(("Wait", "Leave"))
    tasks.record(1, Played(Attempt(1, "Wait", "stop", outcome, 1, 2, None, 1.0, "Private."),
                           "Waited. Old details."))
    tasks.record(1, Played(Attempt(2, "Wait", "limit", None, 3, 4, None, 1.0, None),
                           "It rained. The road is wet."))
    tasks.record(2, Played(Attempt(3, "Leave", "model_error", None, 0, 1, "bad", 1.0, None),
                           None))
    text = render(OrchestratorInput(tasks.tasks, "# Game instructions", "# Memory",
                                    SCREEN))
    assert text.startswith("# Game instructions\n\n# Memory\n\n# Task list")
    assert (f"Task 1: Wait\nAttempt 1 stopped as {outcome} after 1 action.\n"
            "Attempt 2 reached its limit after 3 actions.\nIt rained. The road is wet.") in text
    assert ("Task 2: Leave\nAttempt 3 ended in a model error after 0 actions.\n"
            "No review yet.") in text
    assert "Private." not in text
    assert "Old details." not in text


def test_latest_single_sentence_progress_appears_once() -> None:
    attempt = Attempt(1, "Wait", "limit", None, 2, 2, None, 1.0, None)
    task = Task(1, "Wait", (Played(attempt, "It rained."),))
    text = render(replace(INPUT, tasks=(task,)))
    assert text.count("It rained.") == 1
    assert "See progress under task 1." in text


def test_recent_attempts_span_tasks_in_order_with_full_progress_only_under_tasks() -> None:
    tasks = TaskList(("Wait", "Leave"))
    last = RECENT_ATTEMPTS + 2
    for number in range(1, last + 1):
        task = tasks.task(1 + number % 2)
        attempt = Attempt(number, task.text, "limit", None, 3, 4, None, 1.0, None)
        tasks.record(task.id, Played(attempt, f"Change {number}. Details {number}."))
    text = render(replace(INPUT, tasks=tasks.tasks))
    recent = text.split("# Recent attempts")[1].split("# Current screen")[0].strip().splitlines()
    assert len(recent) == RECENT_ATTEMPTS
    for number, line in enumerate(recent, 3):
        assert line.startswith(f"Attempt {number}")
        assert f"task {1 + number % 2}: reached its limit after 3 actions. Change {number}." in line
        assert "Details" not in line
    assert "(latest)" in recent[-1]
    assert text.count(f"Change {last}. Details {last}.") == 1


@pytest.mark.parametrize(("text", "expected"), [
    ("  Found\na key. Then left.", "Found a key."),
    ("Done! More.", "Done!"),
    ("A clue?\nMaybe.", "A clue?"),
    ("Moved 1.5 steps", "Moved 1.5 steps"),
    ("Reached Mt. Thunder and spoke to Granbull. Then left.",
     "Reached Mt. Thunder and spoke to Granbull."),
    ('Granbull said "Go north." The actor went north.', 'Granbull said "Go north."'),
    ("Mt. Thunder was reached. Then left.", "Mt. Thunder was reached."),
    ("Reached the peak (Mt. Steel) at last. Then left.", "Reached the peak (Mt. Steel) at last."),
    ("E.g. the shop sells berries. More.", "E.g. the shop sells berries."),
    ("", ""),
])
def test_first_sentence_ends_at_the_first_sentence_s_punctuation(text: str,
                                                                 expected: str) -> None:
    assert first_sentence(text) == expected


def answering(monkeypatch: pytest.MonkeyPatch, *answers: object) -> list[dict]:
    sent = []
    replies = iter(answers)

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        body = {"choices": [{"message": {"content": json.dumps(next(replies))}}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setattr(chat, "urlopen", fake_urlopen)
    return sent


def test_request_includes_the_screen_and_only_listed_task_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = answering(monkeypatch, ANSWER)
    orchestrator = ChatOrchestrator(SETTINGS)
    request = replace(INPUT, rejected="Missing new.")
    assert orchestrator.choose(request) == Choice("Why.", 3, "West.")
    assert orchestrator.last_response == {"choices": [{"message": {"content": json.dumps(ANSWER)}}]}
    payload, = sent
    assert payload["max_tokens"] == ORCHESTRATOR_MAX_TOKENS
    response = payload["response_format"]["json_schema"]
    assert response["strict"] is True
    schema = response["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == schema["properties"].keys() == ANSWER.keys()
    assert all(field["type"] == "string" for field in schema["properties"].values())
    assert schema["properties"]["next"]["enum"] == ["task 1", "task 3", "new task", "end"]
    assert schema["properties"]["guidance"]["maxLength"] == GUIDANCE_LENGTH
    system, user = payload["messages"]
    assert system["role"] == "system"
    before, image, after = user["content"]
    assert "# Current screen" in before["text"]
    assert image == chat.image(FRAME)
    assert "Missing new." in after["text"]
    assert before["text"] + after["text"] == render(request)


@pytest.mark.parametrize(("changes", "reason"), [
    (None, "fields"),
    ([], "fields"),
    ({"extra": ""}, "fields"),
    ({"reasoning": None}, "reasoning"),
    ({"next": 3}, "next"),
    ({"guidance": []}, "guidance"),
    ({"new": False}, "new"),
    ({"guidance": "x" * (GUIDANCE_LENGTH + 1)}, "guidance"),
    ({"next": "task 2"}, "next"),
    ({"next": "task 03"}, "next"),
    ({"next": "unknown"}, "next"),
    ({"next": "new task", "new": "  "}, "new"),
    ({"new": "Wait"}, "new"),
    ({"next": "end", "new": "Wait"}, "new"),
])
def test_invalid_answers(changes: object, reason: str) -> None:
    answer = ANSWER | changes if isinstance(changes, dict) else changes
    with pytest.raises(chat.InvalidAnswer, match=reason):
        parse(answer, SETTINGS.name, INPUT)


def test_all_fields_are_required_and_guidance_can_reach_the_limit() -> None:
    for field in ANSWER:
        answer = ANSWER.copy()
        del answer[field]
        with pytest.raises(chat.InvalidAnswer, match=field):
            parse(answer, SETTINGS.name, INPUT)
    guidance = "x" * GUIDANCE_LENGTH
    assert parse(dict(ANSWER, next="end", guidance=guidance), SETTINGS.name, INPUT) == Choice(
        "Why.", None, guidance)


def test_retry_shows_the_reason_and_records_both_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = answering(monkeypatch, dict(ANSWER, next="new task"),
                     dict(ANSWER, next=" new task ", new=" Wait "))
    records = []
    result = orchestrate(ChatOrchestrator(SETTINGS), INPUT, lambda i, r: records.append((i, r)))
    assert result == Choice("Why.", NewTask("Wait"), "West.")
    (original, error), (retry, success) = records
    assert original == INPUT
    assert isinstance(error, OrchestratorError)
    assert retry.rejected and retry.rejected in error.message
    assert retry.rejected in sent[1]["messages"][1]["content"][-1]["text"]
    assert success == result


def test_two_invalid_answers_end_in_error() -> None:
    reason = "x" * (REJECTION_SHOWN + 1)
    scripted = ScriptedOrchestrator(error=chat.InvalidAnswer(reason))
    results = []
    result = orchestrate(scripted, INPUT, lambda i, r: results.append(r))
    assert scripted.inputs == [INPUT, replace(INPUT, rejected=reason[:REJECTION_SHOWN])]
    assert result == OrchestratorError(f"InvalidAnswer: {reason}")
    assert results == [result, result]


def test_an_endpoint_error_is_asked_again_without_a_rejection() -> None:
    scripted = ScriptedOrchestrator(error=TimeoutError("timed out"))
    assert orchestrate(scripted, INPUT) == OrchestratorError("TimeoutError: timed out")
    assert scripted.inputs == [INPUT, INPUT]


def test_other_exceptions_end_the_run_at_once() -> None:
    scripted = ScriptedOrchestrator(error=RuntimeError("offline"))
    assert orchestrate(scripted, INPUT) == OrchestratorError("RuntimeError: offline")
    assert scripted.inputs == [INPUT]


def test_scripted_default_chooses_the_first_task_or_ends() -> None:
    scripted = ScriptedOrchestrator()
    assert scripted.choose(replace(INPUT, tasks=INPUT.tasks[1:])).next == 3
    assert scripted.choose(replace(INPUT, tasks=())).next is None

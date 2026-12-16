"""Actor acting and recent turns through its public API."""

import pytest
from fakes import Game, ScriptedModel, start, votes

from nima import chat
from nima.actions import Press, Stop, Wait
from nima.actor import Actor
from nima.memory import RECENT_TURNS, Context, ModelError
from nima.session import GameState


def actor_with(model, task="Find exit", game_instructions=""):
    actor = Actor(model, game_instructions)
    actor.set_task(task)
    return actor


def test_turns_act_on_the_task_game_instructions_and_recent_turns(tmp_path):
    model = ScriptedModel()
    actor = actor_with(model, task="  Find exit ", game_instructions="Use the map.")
    session = start(tmp_path)
    actor.act(session)
    turn, _ = actor.act(session)
    assert turn.context == Context("Find exit", "Use the map.", turn.context.recent_turns,
                                   GameState(None, None, None))
    assert [entry.action for entry in turn.context.recent_turns] == [Press("A")]
    assert model.calls[-1] == ("call", turn.context, turn.observation.frame)


def test_a_review_reads_the_actor_s_game_instructions_and_the_memory_it_is_given(tmp_path):
    actor = actor_with(ScriptedModel(), game_instructions="# Game instructions")
    session = start(tmp_path)
    turn, _ = actor.act(session)
    memory = "# Memory\n\n## Doors"
    assert turn.context.game_instructions == "# Game instructions"
    input = actor.review_input(session.last_observation, memory)
    assert (input.game_instructions, input.memory) == ("# Game instructions", memory)


def test_a_model_error_is_no_turn_of_the_task(tmp_path):
    actor = actor_with(ScriptedModel(error=RuntimeError("model down")))
    actor.act(start(tmp_path))
    assert actor.turns == ()


def test_the_first_task_keeps_earlier_manual_actions(tmp_path):
    actor = Actor(ScriptedModel())
    session = start(tmp_path)
    actor.manual(session, Press("RIGHT"))
    actor.set_task("Find exit")
    assert [entry.action for entry in actor.recent_turns] == [Press("RIGHT")]


def test_memory_keeps_the_latest_turns_with_their_reasoning(tmp_path):
    model = ScriptedModel(["UP", "DOWN"], reasoning="Head for the door.")
    actor = actor_with(model)
    session = start(tmp_path)
    for _ in range(RECENT_TURNS + 2):
        turn, _ = actor.act(session)
    assert turn.reasoning == "Head for the door."
    assert len(actor.recent_turns) == RECENT_TURNS
    assert actor.recent_turns[-1].observation.screenshot == f"frames/{RECENT_TURNS + 1:06d}.png"
    assert all(entry.reasoning == "Head for the door." for entry in actor.recent_turns)
    assert model.calls[-1][1].recent_turns == turn.context.recent_turns


def test_manual_actions_enter_memory_without_reasoning(tmp_path):
    actor = actor_with(ScriptedModel(reasoning="Press A."))
    session = start(tmp_path)
    actor.act(session)
    actor.manual(session, Press("B"))
    assert [(entry.action, entry.reasoning) for entry in actor.recent_turns] == [
        (Press("A"), "Press A."), (Press("B"), None)]


def test_manual_actions_enter_memory_until_cleared(tmp_path):
    model = ScriptedModel()
    actor = actor_with(model)
    session = start(tmp_path)
    actor.manual(session, Press("RIGHT"))
    assert [entry.action for entry in actor.recent_turns] == [Press("RIGHT")]
    assert actor.recent_turns[0].observation.screenshot == "frames/000000.png"
    actor.act(session)
    assert model.calls[-1][1].recent_turns[0].action == Press("RIGHT")
    actor.reset()
    assert actor.recent_turns == ()


def test_stop_applies_nothing(tmp_path):
    game = Game()
    model = ScriptedModel(stop=votes(True))
    turn, transition = actor_with(model).act(start(tmp_path, game))
    assert turn.action == Stop("complete")
    assert transition is None
    assert game.steps == []
    assert [call[0] for call in model.calls] == ["call"]


def test_incomplete_task_applies_the_chosen_action(tmp_path):
    game = Game()
    turn, transition = actor_with(ScriptedModel(["WAIT"])).act(start(tmp_path, game))
    assert turn.action == Wait()
    assert transition.action_number == 1
    assert game.steps == [(8, ()), (4, ())]


def test_model_failures_become_model_errors(tmp_path):
    model = ScriptedModel(error=RuntimeError("model down"))
    game = Game()
    error, transition = actor_with(model).act(start(tmp_path, game))
    assert isinstance(error, ModelError)
    assert error.message == "RuntimeError: model down"
    assert error.context.task == "Find exit"
    assert transition is None and game.steps == []


class FailingFirst(ScriptedModel):
    """Raise ``errors`` on the first calls, then answer as scripted."""

    def __init__(self, *errors: Exception) -> None:
        super().__init__()
        self.errors = list(errors)

    def call(self, context, frame):
        if self.errors:
            self.calls.append(("call", context, frame))
            raise self.errors.pop(0)
        return super().call(context, frame)


def test_an_invalid_answer_is_asked_again_once_with_why_on_a_new_observation(tmp_path):
    model = FailingFirst(chat.InvalidAnswer("m returned an invalid answer"))
    session = start(tmp_path)
    observed = []

    class Counting:
        def observe(self):
            observed.append(session.observe())
            return observed[-1]

        def apply(self, action):
            return session.apply(action)

    turn, transition = actor_with(model).act(Counting())
    (_, first, _), (_, second, _) = model.calls
    assert first.rejected == "" and second.rejected == "m returned an invalid answer"
    assert turn.context == second and turn.action == Press("A") and transition is not None
    assert len(observed) == 2 and turn.observation is observed[1]


def test_an_endpoint_error_is_asked_again_without_a_rejection(tmp_path):
    model = FailingFirst(TimeoutError("timed out"))
    turn, _ = actor_with(model).act(start(tmp_path))
    assert [context.rejected for _, context, _ in model.calls] == ["", ""]
    assert turn.action == Press("A")


@pytest.mark.parametrize("errors, message", [
    ((chat.InvalidAnswer("bad"), TimeoutError("timed out")),
     "InvalidAnswer: bad; asked again: TimeoutError: timed out"),
    ((RuntimeError("model down"),), "RuntimeError: model down"),
])
def test_a_second_failure_or_one_not_worth_retrying_is_a_model_error(tmp_path, errors, message):
    model = FailingFirst(*errors)
    error, transition = actor_with(model).act(start(tmp_path))
    assert isinstance(error, ModelError) and error.message == message
    assert len(model.calls) == len(errors) and transition is None


def test_each_turn_makes_one_model_call(tmp_path):
    model = ScriptedModel()
    actor_with(model).act(start(tmp_path))
    assert [call[0] for call in model.calls] == ["call"]


def test_a_stop_keeps_its_outcome_and_reasoning(tmp_path):
    model = ScriptedModel(stop=votes(True), outcome="stuck", reasoning="A wall blocks the exit.")
    turn, _ = actor_with(model).act(start(tmp_path))
    assert turn.action == Stop("stuck")
    assert turn.reasoning == "A wall blocks the exit."


def test_missing_task_fails_before_any_model_call(tmp_path):
    model = ScriptedModel()
    actor = Actor(model)
    with pytest.raises(ValueError, match="task"):
        actor.act(start(tmp_path))
    assert model.calls == []


def test_actor_writes_no_files(tmp_path):
    actor_with(ScriptedModel()).act(start(tmp_path))
    assert {path.parent.name for path in tmp_path.rglob("*") if path.is_file()} == {"frames"}


def test_actor_only_needs_observe_and_apply(tmp_path):
    session = start(tmp_path)

    class SessionPort:
        def observe(self):
            return session.observe()

        def apply(self, action):
            return session.apply(action)

    assert actor_with(ScriptedModel()).act(SessionPort())[0].action == Press("A")


"""Actor acting and memory through its public API."""

import pytest
from fakes import Game, ScriptedModel, start, votes

from nima.actions import Press, Stop, Wait
from nima.actor import Actor
from nima.knowledge import Knowledge
from nima.memory import MEMORY_TURNS, Context, ModelError, Progress
from nima.session import GameState


def actor_with(model, task="Find exit", knowledge=""):
    actor = Actor(model, Knowledge(knowledge))
    actor.set_task(task)
    return actor


def test_turns_act_on_the_task_knowledge_and_memory(tmp_path):
    model = ScriptedModel()
    actor = actor_with(model, task="  Find exit ", knowledge="  Use the map.  ")
    session = start(tmp_path)
    actor.act(session)
    turn, _ = actor.act(session)
    assert turn.context == Context("Find exit", "Use the map.", turn.context.memory,
                                   GameState(None, None, None))
    assert [entry.action for entry in turn.context.memory] == [Press("A")]
    assert model.calls[-1] == ("call", turn.context, turn.observation.frame)


def test_notes_are_kept_in_order_and_shown_on_later_turns(tmp_path):
    model = ScriptedModel(["A"], notes=["Done: found Kecleon at the shop.", None,
                                        "Failed: A facing away from Kecleon opened nothing."])
    actor = actor_with(model)
    session = start(tmp_path)
    for _ in range(4):
        actor.act(session)
    assert model.calls[0][1].notes == ()
    assert model.calls[2][1].notes == ("Done: found Kecleon at the shop.",)
    assert actor.notes == model.calls[3][1].notes == (
        "Done: found Kecleon at the shop.", "Failed: A facing away from Kecleon opened nothing.")


def test_a_note_written_again_is_kept_once(tmp_path):
    actor = actor_with(ScriptedModel(notes=["Done: talked to Kecleon.", "Done: talked to Kecleon",
                                            "done: Talked to Kecleon.", "Done: Kecleon talked."]))
    session = start(tmp_path)
    turns = [actor.act(session)[0] for _ in range(4)]
    assert actor.notes == ("Done: talked to Kecleon.", "Done: Kecleon talked.")
    assert [turn.note for turn in turns] == ["Done: talked to Kecleon.", None, None,
                                             "Done: Kecleon talked."]


def test_a_stop_applies_its_note(tmp_path):
    model = ScriptedModel(stop=votes(True), notes=["Done: talked to Kecleon."])
    actor = actor_with(model)
    turn, transition = actor.act(start(tmp_path))
    assert transition is None and turn.note == "Done: talked to Kecleon."
    assert actor.notes == ("Done: talked to Kecleon.",)


def test_a_review_takes_the_place_of_the_notes_it_covered(tmp_path):
    model = ScriptedModel(notes=["Done: a line.", "Found: the exit is north."])
    actor = actor_with(model)
    session = start(tmp_path)
    actor.act(session)
    input = actor.review_input(session.last_observation)
    actor.accept_review(input, Progress("Find exit", "incomplete", "Walked north.", "Evidence."))
    actor.act(session)
    assert model.calls[-1][1].notes == () and actor.notes == ("Found: the exit is north.",)


def test_a_review_reads_the_knowledge_the_turns_were_played_with(tmp_path):
    actor = actor_with(ScriptedModel(), knowledge="Dungeon movement is on a grid.")
    session = start(tmp_path)
    actor.act(session)
    assert actor.review_input(session.last_observation).knowledge == (
        "Dungeon movement is on a grid.")


def test_a_model_error_is_no_turn_of_the_task(tmp_path):
    actor = actor_with(ScriptedModel(error=RuntimeError("model down")))
    actor.act(start(tmp_path))
    assert actor.turns == ()


def test_the_first_task_keeps_earlier_manual_actions(tmp_path):
    actor = Actor(ScriptedModel())
    session = start(tmp_path)
    actor.manual(session, Press("RIGHT"))
    actor.set_task("Find exit")
    assert [entry.action for entry in actor.memory] == [Press("RIGHT")]


def test_memory_keeps_the_latest_turns_with_their_reasoning(tmp_path):
    model = ScriptedModel(["UP", "DOWN"], reasoning="Head for the door.")
    actor = actor_with(model)
    session = start(tmp_path)
    for _ in range(MEMORY_TURNS + 2):
        turn, _ = actor.act(session)
    assert turn.reasoning == "Head for the door."
    assert len(actor.memory) == MEMORY_TURNS
    assert actor.memory[-1].observation.screenshot == f"frames/{MEMORY_TURNS + 1:06d}.png"
    assert all(entry.reasoning == "Head for the door." for entry in actor.memory)
    assert model.calls[-1][1].memory == turn.context.memory


def test_manual_actions_enter_memory_without_reasoning(tmp_path):
    actor = actor_with(ScriptedModel(reasoning="Press A."))
    session = start(tmp_path)
    actor.act(session)
    actor.manual(session, Press("B"))
    assert [(entry.action, entry.reasoning) for entry in actor.memory] == [
        (Press("A"), "Press A."), (Press("B"), None)]


def test_manual_actions_enter_memory_until_cleared(tmp_path):
    model = ScriptedModel()
    actor = actor_with(model)
    session = start(tmp_path)
    actor.manual(session, Press("RIGHT"))
    assert [entry.action for entry in actor.memory] == [Press("RIGHT")]
    assert actor.memory[0].observation.screenshot == "frames/000000.png"
    actor.act(session)
    assert model.calls[-1][1].memory[0].action == Press("RIGHT")
    actor.reset()
    assert actor.memory == ()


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


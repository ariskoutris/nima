"""Agent acting and memory through its public API."""

from dataclasses import fields

import pytest
from fakes import Game, ScriptedModel, start, votes

from nima.actions import Press, Stop, Wait
from nima.agent import (
    MEMORY_TURNS,
    Agent,
    Context,
    ModelError,
    Progress,
    Turn,
)
from nima.review import Review
from nima.session import GameState


def reviewed(verdict, summary):
    return Review(summary, verdict, "Evidence.", (), ())


def agent_with(model, task="Find exit", knowledge=""):
    agent = Agent(model, knowledge)
    agent.set_task(task)
    return agent


def test_turns_act_on_the_task_knowledge_and_memory(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model, task="  Find exit ", knowledge="  Use the map.  ")
    session = start(tmp_path)
    agent.act(session)
    turn, _ = agent.act(session)
    assert turn.context == Context("Find exit", "Use the map.", turn.context.memory,
                                   GameState(None, None, None))
    assert [entry.action for entry in turn.context.memory] == [Press("A")]
    assert model.calls[-1] == ("call", turn.context, turn.observation.frame)


def test_memory_outlasts_a_task_change_with_each_turn_labelled_by_its_task(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.act(session)
    agent.set_task("Talk to Granbull")
    agent.act(session)
    assert [entry.task for entry in model.calls[-1][1].memory] == ["Find exit"]
    assert [entry.task for entry in agent.memory] == ["Find exit", "Talk to Granbull"]


def test_the_previous_task_is_the_last_review_of_the_task_before(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.record_review("Find exit", reviewed("incomplete", "Walked north."))
    agent.record_review("Find exit", reviewed("complete", "Left by the north exit."))
    agent.set_task("Talk to Granbull")
    agent.act(session)
    first = Progress("Find exit", "complete", "Left by the north exit.", "Evidence.")
    assert model.calls[-1][1].previous_task == first
    agent.record_review("Talk to Granbull", reviewed("incomplete", "Granbull not found."))
    agent.set_task("Talk to Granbull")  # a resume keeps the previous task
    agent.act(session)
    assert model.calls[-1][1].previous_task == first
    agent.record_review("Talk to Granbull", reviewed("complete", "Talked to Granbull."))
    agent.set_task("Shop")
    agent.act(session)
    assert model.calls[-1][1].previous_task == Progress(
        "Talk to Granbull", "complete", "Talked to Granbull.", "Evidence.")


def test_a_task_that_acts_after_its_review_has_no_previous_task(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.record_review("Find exit", reviewed("incomplete", "Walked north."))
    agent.act(session)  # the task runs on past its review
    agent.set_task("Talk to Granbull")
    agent.act(session)
    assert model.calls[-1][1].previous_task is None


def test_a_review_becomes_the_task_progress_until_another_task_starts(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.act(session)
    assert model.calls[-1][1].progress is None
    agent.record_review("Find exit", reviewed("incomplete", "Walked north."))
    agent.act(session)
    agent.act(session)
    progress = Progress("Find exit", "incomplete", "Walked north.", "Evidence.")
    assert model.calls[-1][1].progress == progress == agent.progress
    agent.start_task("Find exit")
    agent.act(session)
    assert model.calls[-1][1].progress is None


def test_a_review_of_another_task_is_refused():
    agent = agent_with(ScriptedModel())
    with pytest.raises(ValueError, match="not of the current task"):
        agent.record_review("Talk to Granbull", reviewed("complete", "Talked."))


def test_setting_the_current_task_again_keeps_its_notes_and_turns(tmp_path):
    agent = agent_with(ScriptedModel(notes=["Done: a line."]))
    session = start(tmp_path)
    agent.act(session)
    agent.set_task("  Find exit ")
    assert agent.notes == ("Done: a line.",) and len(agent.turns) == 1


def test_a_task_left_before_its_review_has_no_previous_task(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.record_review("Find exit", reviewed("complete", "Left."))
    agent.set_task("Talk to Granbull")
    agent.set_task("Shop")  # Granbull was never reviewed
    agent.act(session)
    assert model.calls[-1][1].previous_task is None


def test_starting_the_same_task_again_forgets_its_notes_but_not_memory(tmp_path):
    agent = agent_with(ScriptedModel(notes=["Done: a line."]))
    session = start(tmp_path)
    agent.act(session)
    agent.start_task("Find exit")
    assert agent.notes == () and agent.turns == () and len(agent.memory) == 1


def test_cleared_memory_forgets_the_previous_task(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    agent.record_review("Find exit", reviewed("complete", "Left."))
    agent.set_task("Talk to Granbull")
    agent.clear_memory()
    agent.act(start(tmp_path))
    assert model.calls[-1][1].previous_task is None


def test_notes_are_kept_in_order_and_shown_on_later_turns(tmp_path):
    model = ScriptedModel(["A"], notes=["Done: found Kecleon at the shop.", None,
                                        "Failed: A facing away from Kecleon opened nothing."])
    agent = agent_with(model)
    session = start(tmp_path)
    for _ in range(4):
        agent.act(session)
    assert model.calls[0][1].notes == ()
    assert model.calls[2][1].notes == ("Done: found Kecleon at the shop.",)
    assert agent.notes == model.calls[3][1].notes == (
        "Done: found Kecleon at the shop.", "Failed: A facing away from Kecleon opened nothing.")


def test_a_note_written_again_is_kept_once(tmp_path):
    agent = agent_with(ScriptedModel(notes=["Done: talked to Kecleon.", "Done: talked to Kecleon",
                                            "done: Talked to Kecleon.", "Done: Kecleon talked."]))
    session = start(tmp_path)
    turns = [agent.act(session)[0] for _ in range(4)]
    assert agent.notes == ("Done: talked to Kecleon.", "Done: Kecleon talked.")
    assert [turn.note for turn in turns] == ["Done: talked to Kecleon.", None, None,
                                             "Done: Kecleon talked."]


def test_a_new_task_or_cleared_memory_forgets_the_notes(tmp_path):
    model = ScriptedModel(["A"], notes=["Done: a line."] * 3)
    agent = agent_with(model)
    session = start(tmp_path)
    agent.act(session)
    agent.set_task("Find exit")
    assert agent.notes == ("Done: a line.",)  # the same task keeps them
    agent.set_task("Talk to Granbull")
    assert agent.notes == ()
    agent.act(session)
    agent.clear_memory()
    assert agent.notes == ()


def test_a_stop_applies_its_note(tmp_path):
    model = ScriptedModel(stop=votes(True), notes=["Done: talked to Kecleon."])
    agent = agent_with(model)
    turn, transition = agent.act(start(tmp_path))
    assert transition is None and turn.note == "Done: talked to Kecleon."
    assert agent.notes == ("Done: talked to Kecleon.",)


def test_the_task_keeps_its_turns_for_the_review(tmp_path):
    agent = agent_with(ScriptedModel())
    session = start(tmp_path)
    turns = [agent.act(session)[0] for _ in range(MEMORY_TURNS + 1)]
    assert agent.turns == tuple(turns)  # more than memory keeps
    agent.set_task("Talk to Granbull")
    assert agent.turns == ()
    agent.act(session)
    agent.clear_memory()
    assert agent.turns == ()
    agent.act(session)
    agent.record_review("Talk to Granbull", reviewed("incomplete", "Looked around."))
    assert agent.turns == () and len(agent.memory) == 1  # memory stays for the model


def test_a_review_takes_the_place_of_the_notes_it_covered(tmp_path):
    model = ScriptedModel(notes=["Done: a line.", "Found: the exit is north."])
    agent = agent_with(model)
    session = start(tmp_path)
    agent.act(session)
    agent.record_review("Find exit", reviewed("incomplete", "Walked north."))
    agent.act(session)
    assert model.calls[-1][1].notes == () and agent.notes == ("Found: the exit is north.",)


def test_a_model_error_is_no_turn_of_the_task(tmp_path):
    agent = agent_with(ScriptedModel(error=RuntimeError("model down")))
    agent.act(start(tmp_path))
    assert agent.turns == ()


def test_the_first_task_keeps_earlier_manual_actions(tmp_path):
    agent = Agent(ScriptedModel())
    session = start(tmp_path)
    agent.manual(session, Press("RIGHT"))
    agent.set_task("Find exit")
    assert [entry.action for entry in agent.memory] == [Press("RIGHT")]


def test_memory_keeps_the_latest_turns_with_their_reasoning(tmp_path):
    model = ScriptedModel(["UP", "DOWN"], reasoning="Head for the door.")
    agent = agent_with(model)
    session = start(tmp_path)
    for _ in range(MEMORY_TURNS + 2):
        turn, _ = agent.act(session)
    assert turn.reasoning == "Head for the door."
    assert len(agent.memory) == MEMORY_TURNS
    assert agent.memory[-1].observation.screenshot == f"frames/{MEMORY_TURNS + 1:06d}.png"
    assert all(entry.reasoning == "Head for the door." for entry in agent.memory)
    assert model.calls[-1][1].memory == turn.context.memory


def test_manual_actions_enter_memory_without_reasoning(tmp_path):
    agent = agent_with(ScriptedModel(reasoning="Press A."))
    session = start(tmp_path)
    agent.act(session)
    agent.manual(session, Press("B"))
    assert [(entry.action, entry.reasoning) for entry in agent.memory] == [
        (Press("A"), "Press A."), (Press("B"), None)]


def test_manual_actions_enter_memory_until_cleared(tmp_path):
    model = ScriptedModel()
    agent = agent_with(model)
    session = start(tmp_path)
    agent.manual(session, Press("RIGHT"))
    assert [entry.action for entry in agent.memory] == [Press("RIGHT")]
    assert agent.memory[0].observation.screenshot == "frames/000000.png"
    agent.act(session)
    assert model.calls[-1][1].memory[0].action == Press("RIGHT")
    agent.clear_memory()
    assert agent.memory == ()


def test_stop_applies_nothing(tmp_path):
    game = Game()
    model = ScriptedModel(stop=votes(True))
    turn, transition = agent_with(model).act(start(tmp_path, game))
    assert turn.action == Stop("complete")
    assert transition is None
    assert game.steps == []
    assert [call[0] for call in model.calls] == ["call"]


def test_incomplete_task_applies_the_chosen_action(tmp_path):
    game = Game()
    turn, transition = agent_with(ScriptedModel(["WAIT"])).act(start(tmp_path, game))
    assert turn.action == Wait()
    assert transition.action_number == 1
    assert game.steps == [(8, ()), (4, ())]


def test_model_failures_become_model_errors(tmp_path):
    model = ScriptedModel(error=RuntimeError("model down"))
    game = Game()
    error, transition = agent_with(model).act(start(tmp_path, game))
    assert isinstance(error, ModelError)
    assert error.message == "RuntimeError: model down"
    assert error.context.task == "Find exit"
    assert transition is None and game.steps == []


def test_each_turn_makes_one_model_call(tmp_path):
    model = ScriptedModel()
    agent_with(model).act(start(tmp_path))
    assert [call[0] for call in model.calls] == ["call"]


def test_a_stop_keeps_its_outcome_and_reasoning(tmp_path):
    model = ScriptedModel(stop=votes(True), outcome="stuck", reasoning="A wall blocks the exit.")
    turn, _ = agent_with(model).act(start(tmp_path))
    assert turn.action == Stop("stuck")
    assert turn.reasoning == "A wall blocks the exit."


def test_missing_task_fails_before_any_model_call(tmp_path):
    model = ScriptedModel()
    agent = Agent(model)
    with pytest.raises(ValueError, match="task"):
        agent.act(start(tmp_path))
    assert model.calls == []


def test_turn_holds_only_what_the_agent_produced():
    assert {field.name for field in fields(Turn)} == {
        "observation", "context", "action", "reasoning", "note"}


def test_agent_writes_no_files(tmp_path):
    agent_with(ScriptedModel()).act(start(tmp_path))
    assert {path.parent.name for path in tmp_path.rglob("*") if path.is_file()} == {"frames"}


def test_agent_only_needs_observe_and_apply(tmp_path):
    session = start(tmp_path)

    class SessionPort:
        def observe(self):
            return session.observe()

        def apply(self, action):
            return session.apply(action)

    assert agent_with(ScriptedModel()).act(SessionPort())[0].action == Press("A")


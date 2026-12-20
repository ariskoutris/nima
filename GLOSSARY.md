# nima

The words for the agent that plays Pokémon Mystery Dungeon: Red Rescue Team and the runs that
test it. Use them in code, prompts, log fields, flags and docs.

## Roles

**agent**:
The whole system: actor, orchestrator, review and reconcile together.

**actor**:
The role that plays the current task, choosing one action per turn.

**model**:
The endpoint a role sends its requests to; for the actor, what it calls each turn.

**orchestrator**:
The role that keeps the task list and, before each attempt, chooses what to play next and
writes guidance for it.

**review**:
The role that judges an attempt's turns from the screens and game state and writes the task's
progress and learned lines.

**reconcile**:
The role that rewrites memory with a review's learned lines.

**tool**:
A function a model may call during a request to see more before it answers. The actor has none.

**operator**:
The person running the agent, who gives tasks and game instructions and may take control.

## Play

**task**:
A direct command the actor pursues, such as talking to a character.
_Avoid_: goal, objective

**task list**:
The tasks of a run, each with its attempts and latest progress.
_Avoid_: queue

**attempt**:
The actor playing a task from wherever the game is until it stops, reaches its limit, fails or
is interrupted.

**limit**:
An attempt's action budget.

**turn**:
One observation, model call and action of the actor.

**action**:
What the actor chooses each turn: press a button, wait, or stop the task with an outcome
(complete, stuck or invalid).
_Avoid_: move, decision

**hand-off**:
An attempt with the review that follows it, if any.

## What the agent keeps

**guidance**:
What the orchestrator writes for the chosen task from memory and past attempts.

**progress**:
Where a task stands as its latest review wrote it: what is done, what remains, and where the
run stands.
_Avoid_: verdict, status

**learned**:
The lines a review returns that hold on another visit, each with what was seen that shows it.
_Avoid_: findings, facts

**note**:
One line the actor keeps with a turn for its later turns.

**short-term memory**:
The actor's recent turns and the current task's notes, progress and guidance.

**memory**:
What the agent learned in play, as one text that reconcile rewrites. "Memory" alone always means
this.
_Avoid_: guide, knowledge base

**game instructions**:
What the operator tells the agent about how the game works and what it may do. A run never
changes them.

**context**:
What the actor's model gets each turn besides the frame.

## Game and emulator

**RAM-derived game state**:
The limited facts read from RAM that the actor's model gets with a frame.

**teammate**:
A Pokémon on the leader's team in a dungeon other than the leader, whose HP and tile the
RAM-derived game state carries.

**save state**:
A saved emulator state.

**frame**:
An image the program holds.

**screenshot**:
A frame saved as a PNG.

**tick**:
One emulated GBA frame. Counts and durations of them are ticks, never frames.

## Runs

**task file**:
One task per line: the task list a run starts with.

**case**:
One benchmark task.

**chain**:
Benchmark cases played in order in one session, each graded from where the one before left the
game.

**variant**:
One probe configuration.

**steering**:
Reserved for future mid-run operator guidance.

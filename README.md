# nima

An agent that plays Pokémon Mystery Dungeon: Red Rescue Team using a vision model. Give it a task such as talking to a character or buying an item, and watch it play in the browser. You can follow its reasoning and take control between turns.

![The agent talks to Tyranitar and walks back to the center of the square](assets/demo.gif)

## The agent loop

The agent is given a task and operates in a simple loop:

1. Observe the current game state, consisting of the frame and information derived from RAM (e.g. player position).
2. Think about what to do next to complete the task.
3. Choose an action: press a button, wait, or stop the task as complete, stuck or no longer valid.

The game keeps running while the model thinks, as it would for a human player.

To keep the model's context small, only the five most recent turns are kept in memory. The agent can also write short notes to keep information it needs for the task, such as what it has already done or where something is.

When the agent stops, or runs out of actions, a review reads the task's turns and screenshots and judges whether the task is really done. Its summary becomes the task's progress, which the agent sees on later turns so it can resume where it left off. The review also records facts about the game it saw, for long-term memory.

[WIP] A higher-level orchestrator prioritizes and assigns tasks and turns the reviews' findings into long-term memory. This higher level function is necessary to act autonomously for hours, to make decisions informed by past experience and to choose what to explore next.

## Setup

With Python 3.12+ and `uv` installed, run this from the project directory to install the dependencies:

```sh
uv sync
```

Then point the `[game]` section of `config.toml` to your own Red Rescue Team ROM, mGBA Libretro core and starting save state.

The `[model]` section selects the vision model and its OpenAI-compatible endpoint. It defaults to GLM-5.3-Flash through OpenRouter, whose API key goes in `.env` as `OPENROUTER_API_KEY`.

## Run

```sh
uv run --env-file .env -m nima.live
```

Open <http://127.0.0.1:4545>, give tasks in the Tasks tab and press Resume. The orchestrator chooses which task to play, as in a task list run, and the run goes on until you pause it: with no task to play it waits for you to give or edit one. The browser shows the game, the task being played with its guidance, reasoning, actions, notes and the task list. You can pause the agent (after the turn in progress), press buttons yourself, edit or remove tasks, or load a save state, which starts a fresh task list. Sessions are saved under `runs/live/`.

## Benchmark

```sh
uv run --env-file .env -m nima.benchmark
```

The benchmark tests various tasks covering movement, conversations and shop menus. It grades progress from RAM independently of the model's completion claim. Use `--case ID` to run one case, or `--chain square` to play several cases in a row in one session, each graded from where the one before left the game.

Results, frames, save states and model responses are saved under `runs/benchmarks/`. Each run records its settings and input hashes in `config.json`.

## Task list

```sh
uv run --env-file .env -m nima.play_tasks --tasks tasks.txt
```

Plays the tasks in a text file, one per line, from the `[game]` save state, or from another with `--state PATH`. Each task is played in attempts with an action limit, and a review of the task's turns after each attempt judges whether it is done. Before each attempt, an orchestrator chooses the next task in any order: it resumes a task, switches to another, sets one aside (stalled or abandoned) when the attempts show it can't progress, adds a task the reviews point to, or, when every remaining task is set aside, explores for leads. The run ends when the orchestrator chooses no task, after a cap on attempts, or at the first error. The task list, a report, save states and model responses are saved under `runs/tasks/`.

## Development

```sh
uv run python -m pytest -q
uv run ruff check
```

The browser UI tests require Node.js:

```sh
node --test tests/live_ui.test.cjs
```

# nima

An agent that plays Pokémon Mystery Dungeon: Red Rescue Team using a vision model. Give it a task such as talking to a character or buying an item, and watch it play in the browser. You can follow its reasoning and take control between turns.

![The agent talks to Tyranitar and walks back to the center of the square](assets/demo.gif)

## The agent loop

The agent is given a task and operates in a simple loop:

1. Observe the current game state, consisting of the frame and information derived from RAM (e.g. player position).
2. Think about what to do next to complete the task.
3. Choose an action: press a button, wait, or stop the task as complete, stuck or no longer valid.

The game keeps running while the model thinks, as it would for a human player.

To keep the model's context small, only the five most recent turns are kept in short-term memory, along with a one-line note the agent may keep on each turn. After each attempt, a review writes where the task stands, and the agent sees that progress in place of the older turns and their notes.

When the agent stops, or runs out of actions, a review reads the task's turns and screenshots and writes the task's progress: what is done and what shows it, and what remains. The agent sees it on later turns so it can resume where it left off. The review also lists what the turns showed about the game, and a reconcile request merges those lines into the agent's memory of what it learned in play.

[WIP] A higher-level orchestrator reads the progress and the memory, chooses the next task and gives the agent guidance from what was learned. This higher level function is necessary to act autonomously for hours, to choose tasks informed by past experience and to choose what to explore next.

## Setup

With Python 3.12+ and `uv` installed, run this from the project directory to install the dependencies:

```sh
uv sync
```

Then point the `[game]` section of `config.toml` to your own Red Rescue Team ROM, mGBA Libretro core and starting save state. Its `instructions` file, the game instructions, says how the game works and what the agent may do, such as when it may sell items; every model request reads it.

The `[model]` section selects the vision model and its OpenAI-compatible endpoint. It defaults to GLM-5.3-Flash through OpenRouter, whose API key goes in `.env` as `OPENROUTER_API_KEY`.

## Run

```sh
uv run --env-file .env -m nima.live
```

Open <http://127.0.0.1:4545>, give tasks in the Tasks tab and press Resume. The orchestrator chooses which task to play, as in a task list run, and the run goes on until you pause it: with no task to play it waits for you to give or edit one. The browser shows the game, the task being played with its guidance, reasoning, actions, what the reviews learned and the task list. You can pause the agent (after the turn in progress), press buttons yourself, edit or remove tasks, or load a save state, which starts a fresh task list. Sessions are saved under `runs/live/`.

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

Plays the tasks in a text file, one per line, from the `[game]` save state, or from another with `--state PATH`. Each task is played in attempts with an action limit, and a review of the task's turns after each attempt writes its progress. Before each attempt, an orchestrator reads the progress and the memory and chooses the next task in any order: it resumes a task, switches to another or adds one the game points to. The run ends when the orchestrator chooses the end, after a cap on attempts, or at the first error. The task list, a report, the memory, save states and model responses are saved under `runs/tasks/`.

## Development

```sh
uv run python -m pytest -q
uv run ruff check
```

The browser UI tests require Node.js:

```sh
node --test tests/live_ui.test.cjs
```

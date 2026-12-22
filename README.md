# nima

An agent that plays Pokémon Mystery Dungeon: Red Rescue Team using a vision model. Give it a task such as talking to a character or buying an item, and watch it play in the browser. You can follow its reasoning and take control between turns.

![The actor fights through a dungeon corridor and takes the stairs, then the attempt is reviewed, memory is updated and the orchestrator plans the next attempt](assets/demo.gif)

## How it works

The agent works at two levels. An orchestrator makes the high-level decisions about what to pursue and keeps a memory of what has been learned while playing. An actor interacts with the game to complete the tasks the orchestrator assigns.

The actor works in a simple loop:

1. Observe the current game state, consisting of the frame and information derived from RAM (e.g. player position).
2. Think about what to do next to complete the task.
3. Press a button, wait, or stop the task.

The game keeps running while the model thinks, as it would for a human player.

To keep the model's context small, the actor sees only its five most recent turns, along with an append-only scratchpad it keeps.

When the actor completes its task, gives up or reaches its limit of actions, control goes back to the orchestrator. It reviews the attempt, summarizes what was achieved and adds what it learned about the game to the memory. It then chooses the next task to pursue, informed by the memory collected so far, and assigns it to the actor.

## Setup

With Python 3.12+ and `uv` installed, run this from the project directory to install the dependencies:

```sh
uv sync
```

Then point the `[game]` section of `config.toml` to your own Red Rescue Team ROM, mGBA Libretro core and starting save state. Its `instructions` entry points to the game instructions in `nima/operator/game-instructions.md`, which say how the game works and what the agent may do, such as when it may sell items. Every model request reads them, so edit them to change what the agent knows from the start or is allowed to do.

The `[actor]`, `[review]`, `[orchestrator]` and `[reconcile]` sections select the model and OpenAI-compatible endpoint of each role: the actor plays, the review judges each attempt, the orchestrator chooses the next task and reconcile rewrites what the agent learned. They default to Muse Ember 1.1, with GLM-5.3-Flash for reconcile, through OpenRouter, whose API key goes in `.env` as `OPENROUTER_API_KEY`.

## Run

```sh
uv run --env-file .env -m nima.live
```

Open <http://127.0.0.1:4545>, give tasks in the Tasks tab and press Resume. The orchestrator chooses which task to play, as in a task list run, and the run goes on until you pause it. When there is no task left to play, it waits for you to give or edit one. The browser shows the game, the task being played with its guidance, reasoning, actions, what the reviews learned and the task list. You can pause the agent (after the turn in progress), press buttons yourself, edit or remove tasks, or load a save state, which starts a fresh task list. Sessions are saved under `runs/live/`.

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

Plays the tasks in a text file, one per line, from the `[game]` save state, or from another with `--state PATH`. Each task is played in attempts with an action limit, and a review of the task's turns after each attempt writes its progress. Before each attempt, an orchestrator reads the progress and the memory and chooses the next task in any order. It can resume a task, switch to another or add one the game points to. The run ends when the orchestrator chooses the end, after a cap on attempts, or at the first error. The task list, a report, the memory, save states and model responses are saved under `runs/tasks/`.

## Development

```sh
uv run python -m pytest -q
uv run ruff check
```

The browser UI tests require Node.js:

```sh
node --test tests/live_ui.test.cjs
```

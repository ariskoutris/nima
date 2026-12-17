# nima

Vision agent for Pokémon Mystery Dungeon: Red Rescue Team. A solo research project: favour clear
experiments and deletion over backwards compatibility.

## Commands
- Test: `uv run python -m pytest -q`
- Lint: `uv run ruff check` (`--fix` sorts imports)
- Play: `uv run --env-file .env -m nima.live`
- Benchmark: `uv run --env-file .env -m nima.benchmark [--case ID | --chain ID]`
- Task list: `uv run --env-file .env -m nima.play_tasks --tasks FILE [--state PATH]`
- Probe: `uv run --env-file .env -m scripts.probe [--case ID] [--variant NAME]`
- `--env-file .env` supplies the API keys named by `api_key_env` in `config.toml`.
- Don't start benchmarks, probes or model runs unless asked; give the command instead.

## Architecture
- The actor observes the game through frames plus limited RAM-derived game state information
  from the session, and acts only through actions.
- `GameplaySession` is the only code that interacts with the game: it executes inputs, captures
  observations and is the only reader of RAM (`session.ram_state()`).
- The session also uses RAM to time captures. It waits until text finishes
  printing and returns menu frames with the cursor visible. It never skips cutscenes or advances
  dialogue; the actor chooses WAIT.
- The game runs in real time while the model decides. When the window a press would reach (the
  game's mode and its open menu or textbox) changes before the press arrives, the session
  doesn't send it: the turn records it as not sent, it spends none of the attempt's limit (up to a limit's worth of them), and
  the next turn sees the new screen. A wait is always applied.
- Full RAM state from the session goes to the operator (live view), to `benchmark.py` for
  grading and to the run log (`ram.jsonl`) for grading after a run; the actor and its model get
  only the limited RAM-derived game state information.
- Game handling covers a kind of behaviour (all text boxes, all menus), never one screen or game
  state; don't write a handler per case. Name measured timings as constants and say in a comment
  what was measured.

## Scope
- Do what was asked. Mention follow-ups (README, flags, compatibility) in one line; don't add them
  to the plan.
- When the user calls a decision final, delete what it replaces: no versioned files, no flags to
  restore old behaviour.
- Experiment settings live in `scripts/probe.py`. Production code gets a setting only once the user
  adopts it. When an experiment ends, record question → result → decision in local experiment
  notes and delete its code.
- On a correction, change only what it names. If the scope is unclear, restate what changes and
  what stays first.
- Back claims with evidence ("measured on the shop menu and Pokémon list"), not "guaranteed".

## Object design
- Give each module and class one responsibility: the actor decides each action, short-term memory keeps the task's turns, notes and progress and memory keeps what was learned in play (`memory.py`), the session drives the emulator, `attempt.py` executes turns, attempts and tasks with their reviews, reconcile rewrites memory (`reconcile.py`), the orchestrator keeps the task list and chooses the next task (`orchestrator.py`), runners own logging and run output, the live server coordinates operator input, `chat.py` sends model requests. Call another object's public methods instead of reaching into its state.
- Add a Protocol only at a seam with two or more real implementations (e.g. the chat model plus scripted test models). For a single implementation, use the concrete class; no ABCs, factories or registries.
- Compose objects instead of inheriting. To share code, write a module-level function, not a base class.
- Use `@dataclass(frozen=True)` for values passed between components. Only the owning class mutates its state.
- Model closed sets as type unions dispatched with `match`, so adding a variant means one new dataclass plus one case.
- Implement the full protocol in every implementation, including test doubles.
- Fail loudly: raise on invalid input or model output and convert exceptions to an error result in one place. Never substitute a silent default.
- Keep side effects at the edges: the model call sees only the context and frame and never touches the game; the actor applies the action after it returns, and runners own files and logs.

## Names
One term per concept in code, prompts, log fields, flags and docs:
- task: what the actor is currently pursuing; the model ends it by choosing the action `Stop`.
- task list: the tasks of a run, each with its attempts and the progress each attempt's review
  wrote (`orchestrator.TaskList`). It grows into a tree rooted at "beat the game", whose children
  are prerequisites that must be completed first. Until then every task is top-level: given in
  the task file or by the operator, or added by the orchestrator. The operator may also edit a
  task's text, which starts it again as a new command with no attempts, or remove it from the
  list. No code marks a task done: its progress says so, and the orchestrator doesn't choose it
  again. Nothing stops the orchestrator from adding a task the operator removed, or one already
  listed.
- orchestrator: the model request before each attempt in a task list run that reads the game
  instructions and memory, the task list with each task's attempts and latest progress, the
  last `RECENT_ATTEMPTS` attempts across tasks, each by the first sentence of its progress, and
  the current screen with its game state. It returns its reasoning, what to play
  next (a listed task, a new task with its text, or the end) and guidance (`Orchestrator`,
  `ChatOrchestrator`). Its prompt asks it to choose from what the game has shown (requests,
  dialogue, clues and the progress), including what they imply without asking for it, to keep
  choosing a task while its attempts make progress, to change the approach when recent
  attempts repeat a failure, and never to choose a task whose progress shows it done. Its
  answer format names every task by its label ("task 3"). Code rejects a label that names no
  listed task, a new task without text, and text for a new task with any other choice. A
  rejected choice, or an answer cut off or out of format, is asked again once with why, and a
  passing endpoint error once more, then ends the run as an error.
- guidance: at most `GUIDANCE_LENGTH` characters the orchestrator writes for the task it chooses,
  drawn from memory and the attempts (where things are, what failed and why, what worked), citing
  the attempts behind each claim. It is the actor's only source from memory. The actor sees it
  with the task until the next choice, and the review of those turns sees it as a claim to check;
  it is cleared when a task starts.
- action: one `Press(button)`, `Wait()` or `Stop(outcome)`, the closed set in `actions.py`.
  `GameAction` (Press, Wait) is what the game performs; Stop ends the task with its outcome:
  complete, stuck, or invalid (the task no longer makes sense). The why is in that turn's
  reasoning.
- review: the model request after a task stops, or after each attempt (`attempt.play_hand_off`),
  that reads the game instructions and memory, the previous task with its progress, the task's
  progress and the turns since as text (game state, reasoning, notes and actions) with screenshots
  of the first and last turns and the final screen, and may load the screenshots of other turns
  with a tool. It judges from the screens and the game state; the actor's reasoning, notes and
  claims are not evidence. It returns the task's progress and the lines it learned (`Reviewer`,
  `ChatReviewer`). It reads a snapshot of short-term memory (`ReviewInput`), and its progress is
  kept only for the task and turns that snapshot holds (`attempt.review_turns`).
- progress: where a task stands as its latest review wrote it, in prose: what is done and what
  shows it, what remains, and where the run stands (`memory.Progress`). It is the only record of
  whether a task is done. The model sees it on later turns of the task in place of the turns it
  covers; the next review gets it with only the turns since and rewrites it whole. It is cleared
  when a task starts; a task the orchestrator returns to starts with its last progress.
- learned: the lines a review returns about the game that hold on another visit, each with what
  was seen that supports it. What holds only for this visit, such as a dungeon floor's layout,
  stays in the progress. Reconcile merges the lines into memory.
- note: one line the actor keeps with a turn for later turns, or "" (its scratchpad). The model
  sees the notes of the task's turns since its last review, oldest first, and a review's progress
  takes their place. Notes are never edited: a later note corrects an earlier one.
- short-term memory: the recent turns (`recent_turns`, the last `RECENT_TURNS` with their
  reasoning), plus the notes, progress and guidance of the current task, and the previous task
  with its progress (`ShortTermMemory`). Recent turns outlast a task change, each labelled with
  the task it served. Reasoning is shown only with its turn.
- memory: one Markdown text of what the agent learned in play, under `##` headings by subject,
  citing the attempts behind each claim (`memory.Memory`). A task list run, a live session and
  a benchmark case each start one, empty, as `memory.md` in their directory; a chain's cases
  share one. The review and the orchestrator read it; the actor doesn't. "Memory" alone always
  means this. Not "guide". The split between short-term memory and memory is fixed.
- game instructions: what the operator tells the agent, under "## How the game works" and
  "## What you may do" (such as when it may sell), in `operator/game-instructions.md`
  (`[game] instructions` in `config.toml`). Every model request reads them; a run never changes
  them. The review says whether the player kept to "What you may do".
- reconcile: the model request after each review that learned something: it reads the game
  instructions, memory and the learned lines, never the turns, and returns the whole memory
  rewritten (`Reconciler`, `ChatReconciler`), configured by `[reconcile]` in `config.toml`. An
  invalid answer or passing endpoint error is asked again once, saying why an answer was
  rejected. When that fails too, the lines are appended under `## Unreconciled lines`, which the
  next reconcile folds in.
- actor: the part of the agent that plays the current task, one action per turn (`Actor`). It
  reads the game instructions; what was learned in play reaches it only through guidance. When
  the task needs something the game instructions don't let it get, it stops as stuck and says
  what is missing. "agent" names the whole system.
- model: what the actor calls each turn for an action, its reasoning and a note (`Model`,
  `ChatModel`), configured by `[actor]` in `config.toml`; `name` is its endpoint id. The
  review and orchestrator are configured by `[review]` and `[orchestrator]`.
- tool: a function a model may call during a request to see more before it answers, such as
  the review's screenshots (`Tool`, `tools.ask`). The actor has none; its actions are the closed
  set.
- context: what the model acts on each turn besides the current frame: the task, its guidance,
  the game instructions, RAM-derived game state and short-term memory (`memory.Context`).
- RAM-derived game state: the limited facts read from RAM that the model gets with a frame
  (`session.GameState`). A saved emulator state is a save state.
- frame: an image the program holds. screenshot: its saved PNG. tick: one emulated GBA frame;
  counts and durations of them are ticks, never frames.
- attempt: the actor playing a task in real time from wherever the game is, until it stops,
  reaches its limit, its model fails or the operator interrupts it by loading another game state
  (`attempt.play_attempt`). Each has a number, unique within
  its run directory, which its log rows carry. limit: an attempt's action budget. The runner
  records how an attempt ended (stop, limit, model error or interrupted, which is not
  reviewed); the actor is never told its limit.
- hand-off: an attempt with the review of the task after it (`HandOff`). In a task list run the
  orchestrator chooses what follows: the same task resumes with its short-term memory, another
  task starts with its last progress. A benchmark case or chain follows `next_step`: a Stop ends
  the case as stopped; reaching the limit resumes it until the cap of `MAX_ATTEMPTS` marks it
  capped. A model error or failed review ends the run or task as error. Before that, an
  invalid answer or passing endpoint error is asked again once: the actor on a new observation
  and told why its answer was rejected, the review whole.
- task file: one task per line, the task list a run starts with, played in one session from a
  save state (`play_tasks.play_tasks`). The run ends when the orchestrator chooses the end, after
  `MAX_RUN_ATTEMPTS` attempts, or at the first error. A task has no attempt cap of its own.
- case: one benchmark task, played with the normal attempt limit and cap. chain: benchmark cases
  played in order in one session from one save state, graded from wherever the case before left
  the game.
  variant: one probe configuration.
- Don't use "goal" or "decision". "steering" is reserved for future mid-run operator guidance.

## Documentation
- Start every module with a one-line docstring stating its responsibility.
- Write a docstring on a public class or function when its contract isn't obvious from the name and types. Say what it does and guarantees, not how. Add `Raises:` when callers must handle an exception; use Google-style `Args:`/`Returns:` only for non-obvious parameters.
- Write comments that explain why (game quirks, timing, constraints). Delete comments that restate the code, and match the surrounding comment density.
- Delete removed concepts completely: no commented-out code, compatibility aliases or stale names in code, prompts, logs, tests or docs.
- README.md covers setup and the commands it lists; change it only when those change.
- Experiment notes are dated and are not updated afterwards.

## General practice
- Type-hint every public signature. Put constants in UPPER_CASE at module top.
- Define each path, hash, timing and model setting once: paths and model settings in
  `config.toml`, the rest as a constant in its owning module.
- Keep functions small with early returns. Replace boolean parameters that switch behaviour with two functions or an explicit value.
- Prefer the standard library; ask before adding a dependency.
- Test behaviour through public APIs, never private attributes. Every bug fix or new rule gets a test.

## Commits
- Imperative, sentence-case subject with no type prefix; the body explains why. One concern per
  commit.
- Never include unrelated pre-existing changes; list them instead.
- Before committing a non-trivial change, run one review (`/code-review` in Claude Code).

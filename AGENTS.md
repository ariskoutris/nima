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
- `--env-file .env` supplies the API key named by `[model] api_key_env` in `config.toml`.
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
- Full RAM state from the session goes to the operator (live view) and to `benchmark.py` for
  grading; the actor and its model get only the limited RAM-derived game state information.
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
- Give each module and class one responsibility: the actor decides each action, short-term memory keeps the task's turns, notes and progress (`memory.py`), the session drives the emulator, `attempt.py` executes turns, attempts and tasks with their reviews, the orchestrator keeps the task list and chooses the next task (`orchestrator.py`), runners own logging and run output, the live server coordinates operator input, `chat.py` sends model requests. Call another object's public methods instead of reaching into its state.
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
- task list: the tasks of a run, each open, done, capped, stalled or abandoned
  (`orchestrator.TaskList`). It grows into a tree rooted at "beat the game", whose children are
  prerequisites that must be completed first; a prerequisite is added only for a dependency the
  game states (a place closed until an event, a character who asks for something first), never
  for a missing resource. Until then every task is top-level: given in the task file or by the
  operator, added by the orchestrator, or an exploration. The operator may also edit a task's
  text, which opens it again as a new command, or remove it, which abandons it. Code marks a task done on a complete verdict and
  capped at `MAX_ATTEMPTS` attempts since it was opened, an exploration after one.
- orchestrator: the model request before each attempt in a task list run that reads the task
  list with every task's attempts, stops and reviews, and the knowledge, and returns at most one
  update and the next task, or none once no task is open (`Orchestrator`,
  `ChatOrchestrator`). Updates: stall (an
  open or capped task can't progress now, with its blocker: something it needs is missing, or there is
  no lead; it waits until something changes), reopen (a stalled or capped task, citing an attempt or entry newer
  than when it was set aside; a capped task is set aside as of before its last attempt), abandon (the evidence shows it can never be done) and add (a new
  top-level task the reviews or entries point to; never a way to get a missing resource, except
  selling an item the reviews show the team holds several of; never a step of a listed task or
  a guess; not repeating a listed task; at most `MAX_OPEN_ADDED` added
  tasks open at once). Each cites the attempts or entries that show it. Its answer format
  offers each update only for tasks in a state it applies to and names every task, attempt
  and entry by its label ("task 3"). A choice that breaks a rule, or an answer cut off or out
  of format, is asked again once with why, then ends the run as an error. Above `RETRIEVE_ABOVE` shown
  entries it also retrieves at most `RETRIEVE_MAX` of them for the next task.
- exploration: a one-attempt task the orchestrator chooses with `explore` when no task is open
  and one is capped or stalled for no lead: the actor looks for where those tasks can be
  carried out, never for money or items, and stops as complete once it finds one. No update
  changes it; a task reopened on its attempt reads the entries it learned. After
  `MAX_IDLE_EXPLORATIONS` in a row with no reopen or add, it is no longer offered.
- guidance: short lines the orchestrator writes for the task it chooses, drawn only from reviews
  and knowledge entries, never from the actor's stop reasoning (where things are, what failed
  and why, what worked). The actor sees it with the task until the next choice, and the review
  of those turns sees it as a claim to check; it is cleared when a task starts.
- action: one `Press(button)`, `Wait()` or `Stop(outcome)`, the closed set in `actions.py`.
  `GameAction` (Press, Wait) is what the game performs; Stop ends the task with its outcome:
  complete, stuck, or invalid (the task no longer makes sense). The why is in that turn's
  reasoning.
- note: one line the model adds when it learns something that stays true and needed for the
  task, starting with its kind: Done (a part finished), Failed (an attempt that didn't work),
  Wrong (a belief proved false) or Found (where something still needed is). The current state
  and next steps belong in the reasoning. Notes are never changed; a repeat of a note since the
  last review, ignoring case and the final period, is dropped. Notes last until the task's
  next review, whose progress takes their place, and are cleared when a task starts.
- review: the model request after a task stops, or after each attempt
  (`attempt.play_hand_off`), that reads the previous task with its last review's verdict and
  summary, the task's progress and the turns since as text (game state, reasoning, actions and
  notes) with screenshots of key turns (the first, those with a note, the last) and the final
  screen, and may load the screenshots of other turns with a tool.
  It returns a summary, evidence, a verdict, the entries its turns contradict and findings for
  the whole task (`Reviewer`, `ChatReviewer`). It reads a snapshot of the memory (`ReviewInput`), and its progress is kept
  only for the task and turns that snapshot holds (`attempt.review_turns`).
- progress: where a task stands as its latest review judged it: the summary, and the evidence
  for each part of the task, written without turn numbers (`memory.Progress`). The model sees it
  on later turns of the task in place of the notes and turns it covers; the next review gets it
  with only the turns since and rewrites it whole. It is cleared when a task starts; a task the
  orchestrator returns to starts with its last progress.
- verdict: the review's judgement of the task, complete or incomplete. It is complete only when
  evidence from the turns or the progress shows every part done; the actor's claim is not
  evidence.
- finding: a standalone fact about the game that stays true on another visit, recorded by the
  review of a task's turns, with a kind (dialogue, location, mechanic or other), where it applies
  as far as the review is sure ("" when it has no place in mind), and the screenshot and position
  of the turn that shows it, or of the final screen; a turn's screenshot finds its row in the run
  log, which names the task, attempt and turn. What holds only for this visit, such as a dungeon
  floor's layout, stays in the summary and evidence. Each new finding becomes an entry in long-term
  memory; one that repeats an entry confirms it.
- short-term memory: recent reasoning, observations and turns, plus the notes, progress and
  information retrieved for the current task and the previous task with its last review's
  verdict and summary (`ShortTermMemory`). Recent turns outlast a task change, each labelled
  with the task it served. Reasoning is shown only with its turn; a lasting fact later turns
  need goes into a note.
- long-term memory (knowledge): a journal of observations, experiences and information gathered
  during play (`knowledge.Knowledge`). The agent draws on it to plan new tasks, judge which are
  feasible and prioritize; task information comes from here. It starts with prerequisite
  information such as `knowledge/game-facts.md`, and with the entries, retractions and
  confirmations of an earlier run's `knowledge.jsonl` when a runner is given one (`--learned`).
  Each run writes those
  it starts with and learns to its own `knowledge.jsonl`. Not "guide". This two-level split is
  fixed.
- entry: one item of long-term memory learned in play: a review's finding, tagged with the run,
  task and attempt whose review made it (`knowledge.Entry`). Entries are append-only; a finding
  the review marks as a repeat becomes a confirmation, and one repeating the text of an entry
  not retracted, ignoring case and the final period, is dropped.
  The model and the review see every entry not retracted, numbered in the order learned, from
  the turn after the review that made it, the same task's next attempt included. In a task
  list run with more than `RETRIEVE_ABOVE` such entries, the model reads only those the
  orchestrator retrieves for the task plus those the task's own reviews learned; reviews still
  read every entry.
- confirmation: a review's finding that restates an entry it was shown, even in other words
  (`knowledge.Confirmation`), tagged like an entry. It adds no entry; the entry is shown with
  how many times it was seen again. A finding the review marks as restating the game facts is
  dropped.
- retraction: a review's judgement, with evidence, that an entry it was shown is contradicted
  by its turns (`knowledge.Retraction`), tagged like an entry. The entry keeps its number and
  its row, and the model and later reviews no longer see it.
- actor: the part of the agent that plays the current task, one action per turn (`Actor`).
  When the task needs something it lacks, such as money or an item, it stops as stuck and says
  what is missing; it never sells, buys or otherwise gets it. "agent" names the whole system.
- model: what the actor calls each turn for an action and its reasoning (`Model`, `ChatModel`),
  configured by `[model]` in `config.toml`; `name` is its endpoint id.
- tool: a function a model may call during a request to see more before it answers, such as
  the review's screenshots (`Tool`, `tools.ask`). The actor has none; its actions are the closed
  set.
- context: what the model acts on each turn besides the current frame: the task, its guidance,
  knowledge, RAM-derived game state and short-term memory (`memory.Context`).
- RAM-derived game state: the limited facts read from RAM that the model gets with a frame
  (`session.GameState`). A saved emulator state is a save state.
- frame: an image in memory. screenshot: its saved PNG. tick: one emulated GBA frame; counts
  and durations of them are ticks, never frames.
- attempt: the actor playing a task in real time from wherever the game is, until it stops,
  reaches its limit, its model fails or the operator interrupts it by loading another game state
  (`attempt.play_attempt`). Each has a number, unique within
  its run directory, which its log rows carry. limit: an attempt's action budget. The runner
  records how an attempt ended (stop, limit, model error or interrupted, which is not
  reviewed); the actor is never told its limit.
- hand-off: an attempt with the review of the task after it (`HandOff`). In a task list run
  the orchestrator chooses what follows: the same task resumes with its memory, another task
  starts with its last progress. A benchmark case or chain follows `next_step`: done only on a
  complete verdict; a Stop otherwise ends the task as stopped; reaching the limit resumes it
  until the cap of `MAX_ATTEMPTS` marks it capped. A model error or failed review ends the run
  or task as error.
- task file: one task per line, the task list a run starts with, played in one session from a
  save state (`play_tasks.play_tasks`). The run ends when the orchestrator chooses no task,
  after `MAX_RUN_ATTEMPTS` attempts (as none open when no task is left open), or at the first
  error.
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

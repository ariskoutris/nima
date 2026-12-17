# nima

Vision agent for Pokémon Mystery Dungeon: Red Rescue Team. A solo research project: favour clear
experiments and deletion over backwards compatibility.

## Commands
- Test: `uv run python -m pytest -q` and `node --test tests/*.test.cjs` (the live page).
- Lint: `uv run ruff check` (`--fix` sorts imports).
- Run commands are in the README; they take `--env-file .env` for the API keys `config.toml`
  names. Don't start benchmarks, probes or model runs unless asked; give the command instead.
- Current behaviour lives in the owning module and its tests.

## Words
Use the terms in [GLOSSARY.md](GLOSSARY.md), one term per concept in code, prompts, log fields,
flags and docs. Add or change an entry there when a concept is added or renamed, not when its
behaviour changes.

## Research constraints
These keep experiments valid; an agent can't infer them from the code.
- `GameplaySession` is the only code that touches the game and the only reader of RAM. The actor
  sees frames and the limited RAM-derived game state and acts only through actions. Full RAM
  state goes only to the operator, grading and the run log.
- The game runs in real time while models answer. The session never skips cutscenes or advances
  dialogue for the actor; the actor chooses to wait.
- Game handling covers a kind of behaviour (all text boxes, all menus), never one screen or game
  state. Name measured timings as constants and say in a comment what was measured.
- What was learned in play reaches the actor only through guidance; the review and orchestrator
  read memory. The actor is never told its limit.
- The review judges from the screens and game state; the actor's reasoning, notes and claims are
  not evidence. A task's progress is the only record of whether it is done.

## Scope
- Do what was asked. Mention follow-ups in one line; don't add them to the plan.
- When the user calls a choice final, delete what it replaces: no versioned files, no flags to
  restore old behaviour, no compatibility aliases, no mention of the old behaviour.
- Experiment settings live in `scripts/probe.py`. Production code gets a setting only once the
  user adopts it. When an experiment ends, give the user its question → result → decision and
  delete its code.
- On a correction, change only what it names. If the scope is unclear, restate what changes and
  what stays first.
- Back claims with evidence ("measured on the shop menu and Pokémon list"), not "guaranteed".

## Code
- One responsibility per module and class; call another object's public methods instead of
  reaching into its state. Side effects stay at the edges: a model call never touches the game,
  and runners own files and logs.
- Add a Protocol only at a seam with two or more real implementations, and implement all of it
  in each, test doubles included. No ABCs, factories, registries or inheritance for sharing code.
- Values passed between components are frozen dataclasses; closed sets are unions dispatched with
  `match`.
- Fail loudly: raise on invalid input or model output, and never substitute a silent default.
- Define each path and model setting once in `config.toml`, and each other constant once in its
  owning module.
- Replace a boolean parameter that switches behaviour with two functions or an explicit value.
- Prefer the standard library; ask before adding a dependency.
- Test behaviour through public APIs. Every bug fix or new rule gets a test.

## Documentation
- Each module starts with a one-line docstring stating its responsibility. Docstrings state
  contracts that names and types don't; comments say why (game quirks, timing, constraints).
- README.md covers setup and the commands it lists; change it only when those change.

## Commits
- Imperative, sentence-case subject with no type prefix; the body explains why. One concern per
  commit.
- Never include unrelated pre-existing changes; list them instead.
- Run one code review before committing a non-trivial change.

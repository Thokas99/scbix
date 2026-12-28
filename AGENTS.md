# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex/ChatGPT and other agents that
honour `AGENTS.md`. Humans are welcome too.

## What this repo is

scbix brings Rust single cell methods to AnnData. It is a thin layer: ideally
the numerics live upstream and scbix wraps them. A kernel may live here when
AnnData's in-memory layout allows a measurably faster one than upstream's; test
it against the upstream result.

- `scbix/`: the Python package. `scbix/tl/` holds the AnnData entry points,
  `scbix/_validate.py` the shared input checks, `scbix/_scbix.pyi` the stub for
  the compiled extension.
- `src/`: the PyO3 extension (`scbix._scbix`). One module per method
  (`doublets.rs`, `seacells.rs`), errors in `error.rs`.
- Upstream: `bixverse-sc` / `bixverse-sc-data` (bixverse-rs) and `manifolds-rs`.
  Algorithm bugs and missing validation get fixed there, not patched over here.
- `tests/`: pytest. Tests marked `native` need the compiled extension.

## Commands

```bash
uv sync                          # environment, dev group included
uv run maturin develop --release # build the extension into the venv
uv run pytest                    # Python tests
uv run ruff check . && uv run ruff format --check .
uv run ty check
cargo test                       # Rust unit tests in src/
```

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or upstream bixverse-rs) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being
  clever for its own sake.
- Write only the code the task asks for. No speculative options, scaffolding or
  extra tests nobody asked for.
- Trust your own and upstream code. Validate inputs once, at the boundary.
  Don't re-check what the Rust engine hands back, and don't check the same
  thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate
  the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the
  docstring.
- Don't guess APIs or signatures. Read the source (including the upstream crate
  in `~/.cargo/registry`) or ask.
- `pub` Rust items and public Python names may be used by other packages. Ask
  before removing them.
- Don't touch `README.md` or `CHANGELOG.md` unless asked. If a change alters
  behaviour, API or performance, say which docs are now out of date.
- Don't claim something is faster or fixed without measuring it.
- British English everywhere: `normalise`, `behaviour`, `neighbour`.
- No emojis. No em dashes as punctuation.

### Commits

One line, no body: `feat: short description`, `fix: ...`, `refactor: ...`,
`docs: ...`, `test: ...`. Reasoning goes in the PR, not the commit.

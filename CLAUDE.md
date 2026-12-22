Follow the global `ROADMAP.md` protocol (`~/.claude/rules/alessio-preferences.md`, section "Ogni progetto"). Only project-specific rules here.

- Alessio writes or explains the physics parts himself; Claude writes the rest (code structure, tests, plots) and points out gaps and errors.
- Explain every piece of physics (markdown in the notebooks, docstrings with the formulas): why each step, checks, limits.
- Everything in English.
- Layout `src/ tests/ notebooks/ figures/ docs/`; code imports `from .x import`, tests and notebooks `from src.x import`; notebooks start with a cell that moves to the repo root.
- Commands: `uv sync`, `uv run pytest -v`, `uv run ruff check .`, scripts as `uv run python -m src.<module>`.

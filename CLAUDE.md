Follow the global `ROADMAP.md` protocol (`~/.claude/rules/alessio-preferences.md`, section "Ogni progetto"). Only project-specific rules here.

- **Since 2026-11-20 Claude writes everything**, physics and code structure included (before, Alessio wrote them). Alessio checks, studies and asks questions: so every piece of physics must be explained well (markdown in the notebooks, docstrings with the formulas, the why of each step, checks and limits). Everything in English.
- Layout `src/ tests/ notebooks/ figures/ docs/`; code imports `from .x import`, tests and notebooks `from src.x import`; notebooks start with a cell that moves to the repo root.
- Commands: `uv sync`, `uv run pytest -v`, `uv run ruff check .`, scripts as `uv run python -m src.<module>`.

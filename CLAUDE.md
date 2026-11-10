Segui il protocollo globale di `ROADMAP.md` (`~/.claude/rules/alessio-preferences.md`, sezione "Every project"). Il `CLAUDE.md` di un progetto contiene solo regole specifiche del progetto.

- **Il codice Python lo scrive Alessio**: il repo serve a dimostrare le sue skill per una candidatura PhD. Claude spiega, rivede, suggerisce test, ma non scrive codice in `src/` né `tests/` (solo piccoli esempi di sintassi in chat). Documentazione (README, ROADMAP) sì.
- Lavoro diretto su `main`, niente branch/PR: è il repo di studio di Alessio.
- Comandi: `uv sync`, `uv run pytest -v`, `uv run ruff check .`.

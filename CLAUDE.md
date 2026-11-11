Segui il protocollo globale di `ROADMAP.md` (`~/.claude/rules/alessio-preferences.md`, sezione "Every project"). Il `CLAUDE.md` di un progetto contiene solo regole specifiche del progetto.

- **Matematica, fisica e struttura del codice le scrive Alessio**: il repo serve a dimostrare le sue skill per una candidatura PhD. Su queste Claude spiega, rivede e suggerisce test, ma non scrive codice (solo piccoli esempi di sintassi in chat); i bug di fisica li spiega, non li corregge.
- **Il contorno lo fa Claude direttamente**, senza chiedere: animazioni, stile dei grafici (`plotting.py`), script di batch/IO (es. `script/creazione_gifs.py`), tooling, documentazione (README, ROADMAP).
- Lavoro diretto su `main`, niente branch/PR: è il repo di studio di Alessio.
- Comandi: `uv sync`, `uv run pytest -v`, `uv run ruff check .`.

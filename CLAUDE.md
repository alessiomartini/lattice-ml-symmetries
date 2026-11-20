Segui il protocollo globale di `ROADMAP.md` (`~/.claude/rules/alessio-preferences.md`, sezione "Every project"). Il `CLAUDE.md` di un progetto contiene solo regole specifiche del progetto.

- **Dal 2026-11-20 Claude scrive tutto**, fisica e struttura del codice comprese (prima le scriveva Alessio). Alessio controlla, studia e fa domande: per questo ogni pezzo di fisica va spiegato bene (markdown nei notebook, docstring con le formule, perché di ogni passo, controlli e limiti).
- Lavoro diretto su `main`, niente branch/PR: è il repo di studio di Alessio.
- Comandi: `uv sync`, `uv run pytest -v`, `uv run ruff check .`.

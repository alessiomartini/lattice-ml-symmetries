# lattice-ml-symmetries

Simulazioni Monte Carlo di modelli su reticolo (Ising 2D, poi teoria di gauge Z₂ in 3D) e machine learning per riconoscere fasi e simmetrie, comprese le simmetrie generalizzate (1-form). Piano: `ROADMAP.md`.

## Come si usa

```bash
uv sync            # crea .venv e installa le versioni esatte di uv.lock
uv run pytest -v   # esegue i test
```

## Struttura

```
src/lattice_ml_symmetries/   il pacchetto (il codice)
    __init__.py              dice a Python che la cartella è un pacchetto
    ising.py                 modello di Ising 2D
tests/                       i test (fuori dal pacchetto)
```
Layout `src/`: il codice è un pacchetto installato in `.venv` (da `uv sync`), quindi si importa sempre allo stesso modo, da test, notebook e script: `from lattice_ml_symmetries.ising import energy`.

## Il setup, spiegato

### uv
`uv` è il gestore di progetti Python (scritto in Rust, molto veloce). Sostituisce in un solo strumento `pip`, `venv`, `pyenv` e in parte `conda`:
- **scarica la versione di Python** giusta (qui la 3.12, scritta in `.python-version`) senza toccare il Python di sistema (3.14);
- **crea un ambiente virtuale** `.venv/`: una cartella con un Python e dei pacchetti solo per questo progetto, così progetti diversi non si rompono a vicenda (mai installare pacchetti "globalmente");
- **installa le dipendenze** e ne fissa le versioni esatte in `uv.lock`, così chiunque (o tu tra un anno, o un cluster) ricrea lo stesso ambiente con `uv sync`.

Comandi usati:
- `uv init <nome> --python 3.12`: crea il progetto (`pyproject.toml`, `.python-version`, `.gitignore`, `git init`);
- `uv add <pacchetto>`: aggiunge una dipendenza a `pyproject.toml` e la installa;
- `uv add --dev <pacchetto>`: dipendenza solo per lo sviluppo (test, linter), non serve per far girare il codice;
- `uv run <comando>`: esegue il comando dentro `.venv`, senza doverlo "attivare".

### I file del progetto
- `pyproject.toml`: la carta d'identità del progetto (nome, versione Python, dipendenze). È lo standard di Python moderno.
- `uv.lock`: versioni esatte di tutto, anche delle dipendenze delle dipendenze. Non si modifica a mano; va in git.
- `.python-version`: la versione di Python che uv usa qui.
- `.venv/`: l'ambiente installato. **Non** va in git (è nel `.gitignore`): si ricrea con `uv sync`.

### Le librerie
Dipendenze del codice:
- **numpy**: array n-dimensionali e operazioni vettorizzate (il reticolo di spin è un array L×L). Base di tutto il Python scientifico.
- **torch** (PyTorch): reti neurali. Fa tre cose: tensori come numpy ma anche su GPU, **autograd** (calcola da solo i gradienti, cioè la backpropagation) e i mattoni per costruire e addestrare reti (`torch.nn`, ottimizzatori). È lo standard nella ricerca ML insieme a JAX. Qui gira su CPU: la GPU del portatile (MX150, 2 GB) è troppo piccola.
- **matplotlib**: grafici (energia e magnetizzazione vs temperatura, configurazioni, curve di loss).

Dipendenze di sviluppo:
- **pytest**: esegue i test. Trova le funzioni `test_*` nei file `test_*.py` e controlla gli `assert`. I test sono il modo per dimostrare che il codice è corretto (es. energia esatta di configurazioni note, T_c di Onsager).
- **ruff**: linter e formatter: segnala errori e sistema lo stile del codice (`uv run ruff check .`, `uv run ruff format .`).
- **ipykernel**: permette a VS Code di usare `.venv` come kernel dei notebook Jupyter (`.ipynb`).

### VS Code
Editor, con le estensioni Python, Pylance (completamento e controllo dei tipi), Jupyter (notebook dentro l'editor) e Ruff. Interprete: `Ctrl+Shift+P` → "Python: Select Interpreter" → `.venv`.

### git e GitHub
`git` tiene la storia del codice (ogni commit è una versione); `gh` è la CLI di GitHub (crea il repo, apre PR). Il repo è privato finché non è pronto per la candidatura.

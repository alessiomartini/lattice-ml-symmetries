# lattice-ml-symmetries

Simulazioni Monte Carlo di modelli su reticolo (Ising 2D, poi teoria di gauge Z₂ in 3D) e machine learning per riconoscere fasi e simmetrie, comprese le simmetrie generalizzate (1-form). Piano: `ROADMAP.md`.

## Come si usa

Tutti i comandi si danno in un terminale (PowerShell o il terminale di VS Code, `` Ctrl+` ``) **dentro la cartella del progetto**.

```bash
uv sync                   # una volta (e dopo ogni `uv add`): crea .venv e installa le versioni di uv.lock
```

### Notebook o linea di comando? Tutti e due, per cose diverse

| Cosa vuoi fare | Dove | Come |
|---|---|---|
| Esplorare, provare, guardare numeri e figure | notebook (`*.ipynb`) | in VS Code, kernel `.venv`, Shift+Invio esegue una cella |
| Controllare che il codice sia corretto | linea di comando | `uv run pytest -v` |
| Controllare lo stile ed errori comuni | linea di comando | `uv run ruff check .` |
| Sistemare indentazione e spazi | linea di comando | `uv run ruff format .` |
| Simulazioni lunghe e figure finali (dalla tappa 1) | linea di comando | `uv run python <nome>.py` (dalla cartella del repo) |

Regola: le **funzioni** stanno in `ising.py` e `plotting.py` (una sola copia), i **test** in `test_ising.py`, il notebook **importa** e usa, non definisce funzioni. Se una cosa scritta nel notebook ti serve di nuovo, spostala in `ising.py`.

### Notebook
1. Apri `esplora.ipynb`, in alto a destra "Select Kernel" → "Python Environments..." → `.venv`.
2. Come prima cella, così il notebook vede subito le modifiche a `ising.py` senza riavviare:
   ```python
   %load_ext autoreload
   %autoreload 2
   ```
3. Celle **Markdown** per il testo (spiegazioni, cosa ti aspetti), celle **Code** per il codice; i commenti `#` solo per note brevi sulla riga.
4. Se qualcosa si comporta in modo strano: "Restart" del kernel e "Run All".

Gli `assert` nel notebook non sono controllati da nessuno: i controlli veri vanno in `test_ising.py`.

### Prima di ogni commit
```bash
uv run ruff format .
uv run ruff check .
uv run pytest -v
```

## Struttura

Tutto nella cartella principale: per un progetto di pochi file è la struttura più semplice.
```
ising.py           fisica: energia, Metropolis, osservabili (la "libreria")
plotting.py        grafici e animazioni
simulazione.py     lancia le simulazioni e salva le storie in data/
creazione_gifs.py  trasforma le storie in GIF (salta quelle già fatte)
esplora.ipynb, visualizza.ipynb   notebook: provare e guardare i risultati
test_ising.py      i test (pytest)
data/              risultati, ignorati da git (si rigenerano dagli script)
```
Gli import sono diretti (`from ising import energy`) perché i file stanno nella stessa cartella. Script e notebook vanno lanciati dalla cartella del repo, così trovano `data/`. In `pyproject.toml`, `package = false` dice a uv che non è un pacchetto da installare, e `pythonpath = ["."]` fa trovare `ising.py` a pytest.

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

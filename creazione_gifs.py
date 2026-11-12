# questo script mi serve per trasformare le storie delle simulazioni che ho fatto in gif
# uso (dalla cartella del repo): uv run python creazione_gifs.py

import re
from pathlib import Path

import numpy as np

from plotting import save_animation

# cartella data/ del repo, calcolata da dove sta questo file (cosi' funziona da qualunque cartella lo lanci)
cartella_dati = Path(__file__).resolve().parent / "data"

for percorso_file in sorted(cartella_dati.glob("evoluzione_ising*.npz")):
    gif = percorso_file.with_suffix(".gif")  # stesso nome, estensione .gif
    if gif.exists():
        print(f"Gia' fatto: {percorso_file.name}")
        continue

    print(f"Creo la gif di: {percorso_file.name}")
    storia = np.load(percorso_file)["spins"]  # gia' sottocampionate ogni `ogni_salva` sweep
    ogni = max(1, len(storia) // 100)  # al massimo ~100 frame per gif
    J = float(re.search(r"_J([-\d.]+)_", percorso_file.name).group(1))  # J letto dal nome del file
    save_animation(storia, percorso_file, J=J, ogni=ogni)

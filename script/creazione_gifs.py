# questo script mi serve per trasformare le storie delle simulazioni che ho fatto in gif
# uso (dalla cartella del repo): uv run python script/creazione_gifs.py

import re
from pathlib import Path

import numpy as np

from lattice_ml_symmetries.plotting import save_animation_configuration, save_animation_links

# cartella data/ del repo, calcolata da dove sta questo file (cosi' funziona da qualunque cartella lo lanci)
cartella_dati = Path(__file__).resolve().parent.parent / "data"

for percorso_file in sorted(cartella_dati.glob("evoluzione_ising*.npy")):
    base = percorso_file.with_suffix("")  # stesso nome senza ".npy"
    gif_configurazione = Path(f"{base}_configuration.gif")
    gif_links = Path(f"{base}_links.gif")

    if gif_configurazione.exists() and gif_links.exists():
        print(f"Gia' fatto: {percorso_file.name}")
        continue

    print(f"Creo le gif di: {percorso_file.name}")
    storia = np.load(percorso_file)
    ogni = max(1, len(storia) // 100)  # al massimo ~100 frame per gif
    J = float(re.search(r"_J([-\d.]+)_", percorso_file.name).group(1))  # J letto dal nome del file

    if not gif_configurazione.exists():
        save_animation_configuration(storia, percorso_file, ogni=ogni)
    if not gif_links.exists():
        save_animation_links(storia, percorso_file, J=J, ogni=ogni)

"""Turn every simulation history in data/ into a GIF (spins and link energies side by side).

Usage (from the repo folder): uv run python -m src.make_gifs   (skips GIFs that already exist)
"""

import re
from pathlib import Path

import numpy as np

from .plotting import save_animation

data_dir = Path(__file__).resolve().parent.parent / "data"  # works from any working directory

for path in sorted(data_dir.glob("ising_*.npz")):
    gif = path.with_suffix(".gif")
    if gif.exists():
        print(f"Already done: {path.name}")
        continue

    print(f"Making GIF: {path.name}")
    history = np.load(path)["spins"]  # already subsampled every `save_every` sweeps
    every = max(1, len(history) // 100)  # at most ~100 frames per GIF
    J = float(re.search(r"_J([-\d.]+)_", path.name).group(1))  # J from the file name
    save_animation(history, path, J=J, every=every)

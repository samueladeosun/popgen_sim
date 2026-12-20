"""Fixation probability against selection: three simulators vs theory.

Run:  python examples/fixation_vs_selection.py
Writes docs/figures/fixation_vs_selection.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import popgensim as pg

N, x0, n_reps = 50, 0.1, 4000
s_values = np.linspace(-0.04, 0.08, 9)
rng = np.random.default_rng(2026)

s_fine = np.linspace(s_values[0], s_values[-1], 200)
kimura = [pg.kimura_fixation_probability(N, x0, s) for s in s_fine]
# Moran with our rates has effective size N/2, so simulate it with 2N individuals
moran_exact = [pg.moran_fixation_probability(2 * N, round(2 * N * x0), s) for s in s_fine]

sims = {"Wright-Fisher": [], "Moran (size 2N)": [], "Diffusion (Euler-Maruyama)": []}
for s in s_values:
    sims["Wright-Fisher"].append(pg.wright_fisher_absorption(N, x0, s, n_reps, rng))
    sims["Moran (size 2N)"].append(pg.moran_absorption(2 * N, round(2 * N * x0), s, n_reps, rng))
    sims["Diffusion (Euler-Maruyama)"].append(
        pg.diffusion_absorption(N, x0, s, dt=0.05, n_reps=n_reps, rng=rng)
    )

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(s_fine, kimura, color="0.2", lw=2, label="Kimura diffusion formula")
ax.plot(s_fine, moran_exact, color="0.5", lw=1, ls="--", label="Moran exact formula")
markers = {"Wright-Fisher": "o", "Moran (size 2N)": "s", "Diffusion (Euler-Maruyama)": "^"}
for k, (name, results) in enumerate(sims.items()):
    p = np.array([r.fixation_probability for r in results])
    se = np.array([r.fixation_se for r in results])
    ax.errorbar(
        s_values + (k - 1) * 0.002, p, yerr=2 * se, fmt=markers[name], ms=5, capsize=2, label=name
    )
ax.set_xlabel("selection coefficient s")
ax.set_ylabel("fixation probability")
ax.set_title(f"N = {N}, initial frequency {x0}, {n_reps} replicates (bars: ±2 SE)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()

out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "fixation_vs_selection.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(f"wrote {out}")

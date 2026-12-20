# popgensim

Fast simulations of genetic drift and selection in a population, where every
simulator is tested against an exact mathematical result.

![Fixation probability vs selection](docs/figures/fixation_vs_selection.png)

## Why

A new gene variant either spreads through a population or disappears, and chance
plays a large part in which one happens. Population genetics has three standard
models of this: the Moran model, the Wright–Fisher model and their diffusion limit.
They are supposed to agree for large populations, but a simulation that merely
"looks right" can be off by a factor of two without anyone noticing.

This package implements all three and checks each one against formulas that are
known exactly: the probability that a variant takes over, how fast genetic
variation is lost, and how long it takes until the outcome is decided. The tests
are statistical and deterministic, so a wrong result fails, not just a crash.

## What is in it

| Model | Simulator | Checked against (exact unless stated) |
|---|---|---|
| Moran (continuous time) | `moran_paths`, `moran_absorption` (Gillespie) | fixation probability (gambler's ruin); neutral: E[X_t] = x₀ and E[X_t(1−X_t)] = x₀(1−x₀)e^{−2t/N} |
| Wright–Fisher (generations) | `wright_fisher_paths`, `wright_fisher_absorption` | neutral: E[X_t(1−X_t)] = x₀(1−x₀)(1−1/N)^t; Kimura fixation (approximate for WF) |
| Diffusion dX = sX(1−X)dt + √(X(1−X)/N) dW | `diffusion_paths`, `diffusion_absorption` (Euler–Maruyama) | Kimura fixation; neutral mean absorption time −2N[x log x + (1−x) log(1−x)] (exact for the diffusion, approximate for WF) |

All simulators run many replicates at once (vectorised NumPy) and take a
`numpy.random.Generator`, so every result is reproducible from a seed.

**Convention.** With the Moran rates used here (i → i±1 at rate i(N−i)/N, times
1+s upward), the diffusion limit has variance 2x(1−x)/N per unit time, so a Moran
population of size 2N matches a Wright–Fisher population of size N. The figure
above uses this.

## Install

```bash
git clone https://github.com/samueladeosun/popgen_sim.git
cd popgen_sim
pip install -e ".[dev]"
```

## Quick start

```python
import numpy as np
import popgensim as pg

rng = np.random.default_rng(1)
res = pg.wright_fisher_absorption(N=100, x0=0.1, s=0.02, n_reps=10_000, rng=rng)
print(res.fixation_probability, "+/-", res.fixation_se)
print(pg.kimura_fixation_probability(N=100, x0=0.1, s=0.02))
```

Reproduce the figure:

```bash
python examples/fixation_vs_selection.py
```

## Tests

```bash
pytest -q
```

The tests are statistical: each simulated mean must lie within about four
standard errors of its theoretical value. Seeds are fixed, so the tests are
deterministic. CI runs them on Python 3.10–3.12.

## Roadmap

- [ ] mutation (two-way) and the stationary Beta distribution
- [ ] diploid Wright–Fisher with dominance
- [ ] tau-leaping for large N, with a speed/accuracy benchmark
- [ ] a short write-up: "Three ways to simulate genetic drift, and how to know they are right"

## About

I am a PhD student in probability theory at the University of Freiburg, working on
stochastic models of transposable elements ("jumping genes") in populations. This
package grew out of the simulation side of that work.

[LinkedIn](https://www.linkedin.com/in/samuel-ayomide-adeosun-5943521a7) · [Website](https://samueladeosun.github.io)

## Acknowledgement

Developed with the help of Claude (Anthropic), an AI assistant.

## License

MIT

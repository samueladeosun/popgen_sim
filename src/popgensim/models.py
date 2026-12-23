"""Vectorised simulators: many independent replicates at once.

All functions take a ``numpy.random.Generator`` so results are reproducible.
Conventions are those of :mod:`popgensim.theory`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Absorption:
    """Outcome of running replicates until loss or fixation."""

    fixed: np.ndarray  # bool, True if A fixed
    time: np.ndarray  # absorption time (Moran: continuous; WF/diffusion: generations)

    @property
    def fixation_probability(self) -> float:
        return float(self.fixed.mean())

    @property
    def fixation_se(self) -> float:
        p = self.fixation_probability
        return float(np.sqrt(p * (1 - p) / self.fixed.size))


def _check(N: int, n_reps: int) -> None:
    if N < 1 or n_reps < 1:
        raise ValueError("N and n_reps must be positive")


def _check_count(N: int, i0: int, s: float) -> None:
    if not 0 <= i0 <= N:
        raise ValueError("need 0 <= i0 <= N")
    if s <= -1:
        raise ValueError("need s > -1")


def _check_positive(**kw: float) -> None:
    for name, val in kw.items():
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be positive and finite")


def _check_freq(x0: float, s: float) -> None:
    if not 0.0 <= x0 <= 1.0:
        raise ValueError("need 0 <= x0 <= 1")
    if s <= -1:
        raise ValueError("need s > -1")


# ---------------------------------------------------------------- Moran ---


def moran_rates(i: np.ndarray, N: int, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Up- and down-rates of the Moran chain at counts i."""
    base = i * (N - i) / N
    return (1 + s) * base, base


def moran_paths(
    N: int, i0: int, s: float, t_grid: np.ndarray, n_reps: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact (Gillespie) Moran simulation recorded on a time grid.

    Returns an array of shape (n_reps, len(t_grid)) with the counts of A.
    """
    _check(N, n_reps)
    _check_count(N, i0, s)
    t_grid = np.asarray(t_grid, dtype=float)
    if np.any(np.diff(t_grid) < 0):
        raise ValueError("t_grid must be non-decreasing")
    out = np.empty((n_reps, t_grid.size), dtype=np.int64)
    i = np.full(n_reps, i0, dtype=np.int64)
    t = np.zeros(n_reps)
    k = np.zeros(n_reps, dtype=np.int64)  # next grid index to record
    reps = np.arange(n_reps)
    while True:
        up, down = moran_rates(i, N, s)
        total = up + down
        with np.errstate(divide="ignore"):
            dt = np.where(
                total > 0, rng.exponential(1.0, n_reps) / np.where(total > 0, total, 1), np.inf
            )
        t_next = t + dt
        # record the current state at every grid time in [t, t_next)
        while True:
            m = k < t_grid.size
            m[m] &= t_grid[k[m]] < t_next[m]
            if not m.any():
                break
            out[reps[m], k[m]] = i[m]
            k[m] += 1
        active = k < t_grid.size
        if not active.any():
            return out
        go_up = rng.random(n_reps) * total < up
        i = np.where(active, i + np.where(go_up, 1, -1), i)
        t = t_next


def moran_absorption(
    N: int, i0: int, s: float, n_reps: int, rng: np.random.Generator
) -> Absorption:
    """Run the Moran chain until loss or fixation (exact, continuous time)."""
    _check(N, n_reps)
    _check_count(N, i0, s)
    i = np.full(n_reps, i0, dtype=np.int64)
    t = np.zeros(n_reps)
    alive = (i > 0) & (i < N)
    while alive.any():
        idx = np.flatnonzero(alive)
        up, down = moran_rates(i[idx], N, s)
        total = up + down
        t[idx] += rng.exponential(1.0, idx.size) / total
        i[idx] += np.where(rng.random(idx.size) * total < up, 1, -1)
        alive[idx] = (i[idx] > 0) & (i[idx] < N)
    return Absorption(fixed=i == N, time=t)


# --------------------------------------------------------- Wright-Fisher ---


def _selected(x: np.ndarray, s: float) -> np.ndarray:
    return (1 + s) * x / (1 + s * x)


def wright_fisher_paths(
    N: int, x0: float, s: float, generations: int, n_reps: int, rng: np.random.Generator
) -> np.ndarray:
    """Wright-Fisher frequencies, shape (n_reps, generations + 1)."""
    _check(N, n_reps)
    if generations < 0:
        raise ValueError("generations must be >= 0")
    _check_freq(x0, s)
    out = np.empty((n_reps, generations + 1))
    x = np.full(n_reps, float(x0))
    out[:, 0] = x
    for g in range(1, generations + 1):
        x = rng.binomial(N, _selected(x, s)) / N
        out[:, g] = x
    return out


def wright_fisher_absorption(
    N: int, x0: float, s: float, n_reps: int, rng: np.random.Generator, max_gen: int = 10**7
) -> Absorption:
    """Run Wright-Fisher until loss or fixation."""
    _check(N, n_reps)
    _check_freq(x0, s)
    x = np.full(n_reps, float(x0))
    t = np.zeros(n_reps)
    alive = (x > 0) & (x < 1)
    g = 0
    while alive.any():
        g += 1
        if g > max_gen:
            raise RuntimeError("max_gen reached before absorption")
        idx = np.flatnonzero(alive)
        x[idx] = rng.binomial(N, _selected(x[idx], s)) / N
        t[idx] = g
        alive[idx] = (x[idx] > 0) & (x[idx] < 1)
    return Absorption(fixed=x == 1, time=t)


# -------------------------------------------------------------- diffusion ---


def diffusion_paths(
    N: int,
    x0: float,
    s: float,
    t_max: float,
    dt: float,
    n_reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Euler-Maruyama for dX = s X(1-X) dt + sqrt(X(1-X)/N) dW, absorbed at 0 and 1.

    Returns (times, paths) with paths of shape (n_reps, len(times)).
    The scheme is clipped to [0, 1]. Measured against exact diffusion formulas
    (N = 50), the resulting bias in fixation probability and mean absorption time
    is below 1% for dt <= 0.05; use a smaller dt if you need more.
    """
    _check(N, n_reps)
    _check_freq(x0, 0.0)
    _check_positive(t_max=t_max, dt=dt)
    n_steps = int(np.ceil(t_max / dt))
    times = np.arange(n_steps + 1) * dt
    out = np.empty((n_reps, n_steps + 1))
    x = np.full(n_reps, float(x0))
    out[:, 0] = x
    sq = np.sqrt(dt)
    for k in range(1, n_steps + 1):
        v = x * (1 - x)
        x = np.clip(x + s * v * dt + np.sqrt(v / N) * sq * rng.standard_normal(n_reps), 0.0, 1.0)
        out[:, k] = x
    return times, out


def diffusion_absorption(
    N: int,
    x0: float,
    s: float,
    dt: float,
    n_reps: int,
    rng: np.random.Generator,
    max_steps: int = 10**8,
) -> Absorption:
    """Euler-Maruyama until the clipped path hits 0 or 1 (time in generations)."""
    _check(N, n_reps)
    _check_freq(x0, 0.0)
    _check_positive(dt=dt)
    x = np.full(n_reps, float(x0))
    t = np.zeros(n_reps)
    alive = (x > 0) & (x < 1)
    sq = np.sqrt(dt)
    steps = 0
    while alive.any():
        steps += 1
        if steps > max_steps:
            raise RuntimeError("max_steps reached before absorption")
        idx = np.flatnonzero(alive)
        xi = x[idx]
        v = xi * (1 - xi)
        xi = np.clip(xi + s * v * dt + np.sqrt(v / N) * sq * rng.standard_normal(idx.size), 0, 1)
        x[idx] = xi
        t[idx] += dt
        alive[idx] = (xi > 0) & (xi < 1)
    return Absorption(fixed=x == 1, time=t)

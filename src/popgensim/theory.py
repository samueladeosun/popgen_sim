"""Exact and diffusion formulas used to check the simulators.

Conventions (haploid population of size N, two types A and a):

* Moran model (continuous time): the number i of A individuals jumps
  i -> i+1 at rate (1+s) i (N-i) / N and i -> i-1 at rate i (N-i) / N.
* Wright-Fisher model (discrete generations): X' = Bin(N, p_s) / N with
  p_s = (1+s) x / (1 + s x).
* Diffusion (time in generations): dX = s X(1-X) dt + sqrt(X(1-X)/N) dW.
"""

from __future__ import annotations

import numpy as np


def _ruin_ratio(u: float, v: float, c: float) -> float:
    """(1 - exp(-c u)) / (1 - exp(-c v)) for 0 <= u <= v, without overflow.

    For c < 0, multiply through by exp(c v) so every exponent is <= 0:
    the ratio equals exp(c (v - u)) * expm1(c u) / expm1(c v).
    """
    if c == 0:
        return u / v
    if c > 0:
        return float(np.expm1(-c * u) / np.expm1(-c * v))
    return float(np.exp(c * (v - u)) * np.expm1(c * u) / np.expm1(c * v))


def _check_unit(N: float, x0: float) -> None:
    if N <= 0 or not 0.0 <= x0 <= 1.0:
        raise ValueError("need N > 0 and 0 <= x0 <= 1")


def moran_fixation_probability(N: int, i0: int, s: float) -> float:
    """Exact probability that A fixes in the Moran model, started from i0 copies.

    The embedded jump chain is a gambler's ruin with ratio r = 1 + s of up- to
    down-rates, so P = (1 - r^{-i0}) / (1 - r^{-N}); for s = 0 this is i0 / N.
    """
    if N < 1 or int(i0) != i0 or not 0 <= i0 <= N:
        raise ValueError("need N >= 1 and an integer 0 <= i0 <= N")
    if s <= -1:
        raise ValueError("need s > -1")
    # r^{-i} = exp(-i log1p(s)); log1p keeps small s accurate
    return _ruin_ratio(i0, N, float(np.log1p(s)))


def kimura_fixation_probability(N: int, x0: float, s: float) -> float:
    """Diffusion approximation (Kimura) of the fixation probability.

    For dX = s X(1-X) dt + sqrt(X(1-X)/N) dW the scale function gives
    u(x) = (1 - exp(-2 N s x)) / (1 - exp(-2 N s)); for s = 0, u(x) = x.
    """
    if not 0.0 <= x0 <= 1.0:
        raise ValueError("need 0 <= x0 <= 1")
    return _ruin_ratio(x0, 1.0, 2.0 * N * s)


def moran_expected_heterozygosity(N: int, x0: float, t: np.ndarray | float) -> np.ndarray:
    """E[X_t (1 - X_t)] in the neutral (s = 0) Moran model: x0 (1 - x0) exp(-2 t / N).

    Exact: with f(x) = x(1-x) and jumps of size h = 1/N at rate N x (1-x) each way,
    the generator gives Gf(x) = -2 h^2 N x(1-x) = -(2/N) f(x).
    """
    _check_unit(N, x0)
    return x0 * (1 - x0) * np.exp(-2 * np.asarray(t, dtype=float) / N)


def wf_expected_heterozygosity(N: int, x0: float, t: np.ndarray | int) -> np.ndarray:
    """E[X_t (1 - X_t)] in the neutral Wright-Fisher model: x0 (1 - x0) (1 - 1/N)^t.

    Exact: E[X'(1 - X') | X = x] = x - (x^2 + x(1-x)/N) = x(1-x)(1 - 1/N).
    """
    _check_unit(N, x0)
    return x0 * (1 - x0) * (1 - 1 / N) ** np.asarray(t, dtype=float)


def neutral_mean_absorption_time(N: int, x0: float) -> float:
    """Diffusion approximation of the mean time (in generations) to loss or fixation.

    For dX = sqrt(X(1-X)/N) dW:  E[T] = -2N [x0 log x0 + (1-x0) log(1-x0)].
    Exact for the diffusion only; for discrete Wright-Fisher it is an approximation
    (N = 50, x0 = 0.5: exact WF mean 67.5 generations vs 69.3 from this formula).
    """
    _check_unit(N, x0)
    if x0 in (0.0, 1.0):
        return 0.0
    return float(-2 * N * (x0 * np.log(x0) + (1 - x0) * np.log(1 - x0)))

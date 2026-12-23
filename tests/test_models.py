"""Statistical tests: simulated quantities must match theory within ~4 standard errors.

Seeds are fixed, so the tests are deterministic.
"""

import numpy as np
import pytest

import popgensim as pg


def rng(seed=0):
    return np.random.default_rng(seed)


def within(estimate, target, se, k=4.0):
    return abs(estimate - target) <= k * se


# ---------------------------------------------------------------- Moran ---


@pytest.mark.parametrize("s", [0.0, 0.05, -0.03])
def test_moran_fixation_matches_exact(s):
    N, i0, n = 40, 8, 20_000
    res = pg.moran_absorption(N, i0, s, n, rng(1))
    exact = pg.moran_fixation_probability(N, i0, s)
    assert within(res.fixation_probability, exact, np.sqrt(exact * (1 - exact) / n))


def test_moran_paths_martingale_and_heterozygosity():
    N, i0, n = 50, 15, 20_000
    t = np.array([0.0, 5.0, 20.0, 60.0])
    counts = pg.moran_paths(N, i0, 0.0, t, n, rng(2))
    x = counts / N
    assert np.all(counts[:, 0] == i0)
    # neutral: E[X_t] = x0
    se = x.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(x.mean(axis=0) - i0 / N) <= 4 * se + 1e-12)
    # E[X_t(1-X_t)] = x0(1-x0) exp(-2t/N)
    h = x * (1 - x)
    target = pg.moran_expected_heterozygosity(N, i0 / N, t)
    se_h = h.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(h.mean(axis=0) - target) <= 4 * se_h + 1e-12)


def test_moran_paths_stay_in_range_and_absorb():
    N = 10
    counts = pg.moran_paths(N, 5, 0.2, np.linspace(0, 200, 11), 500, rng(3))
    assert counts.min() >= 0 and counts.max() <= N
    final = counts[:, -1]
    assert np.all((final == 0) | (final == N))


# --------------------------------------------------------- Wright-Fisher ---


def test_wf_heterozygosity_exact():
    N, x0, n, G = 30, 0.4, 40_000, 20
    x = pg.wright_fisher_paths(N, x0, 0.0, G, n, rng(4))
    h = (x * (1 - x)).mean(axis=0)
    se = (x * (1 - x)).std(axis=0, ddof=1) / np.sqrt(n)
    target = pg.wf_expected_heterozygosity(N, x0, np.arange(G + 1))
    assert np.all(np.abs(h - target) <= 4 * se + 1e-12)


def test_wf_fixation_close_to_kimura():
    N, x0, s, n = 100, 0.1, 0.02, 20_000
    res = pg.wright_fisher_absorption(N, x0, s, n, rng(5))
    kim = pg.kimura_fixation_probability(N, x0, s)
    # the diffusion error at N = 100 (exact WF 0.3338 vs Kimura 0.3358) is about 0.6 SE here
    assert within(res.fixation_probability, kim, res.fixation_se, k=4.5)


# -------------------------------------------------------------- diffusion ---


def test_diffusion_fixation_close_to_kimura():
    N, x0, s, n = 50, 0.2, 0.04, 20_000
    res = pg.diffusion_absorption(N, x0, s, dt=0.05, n_reps=n, rng=rng(6))
    kim = pg.kimura_fixation_probability(N, x0, s)
    assert within(res.fixation_probability, kim, res.fixation_se, k=4.5)


def test_diffusion_neutral_absorption_time():
    N, x0, n = 50, 0.5, 10_000
    res = pg.diffusion_absorption(N, x0, 0.0, dt=0.02, n_reps=n, rng=rng(7))
    target = pg.neutral_mean_absorption_time(N, x0)
    se = res.time.std(ddof=1) / np.sqrt(n)
    # Euler-Maruyama bias at dt = 0.02 is ~0.1% (measured); allow 1% on top of the noise
    assert abs(res.time.mean() - target) <= 4 * se + 0.01 * target


def test_diffusion_paths_shape_and_range():
    times, x = pg.diffusion_paths(20, 0.5, 0.0, t_max=10, dt=0.1, n_reps=100, rng=rng(8))
    assert x.shape == (100, times.size)
    assert x.min() >= 0 and x.max() <= 1


def test_reproducible_with_seed():
    a = pg.wright_fisher_paths(20, 0.3, 0.01, 10, 5, rng(9))
    b = pg.wright_fisher_paths(20, 0.3, 0.01, 10, 5, rng(9))
    np.testing.assert_array_equal(a, b)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        pg.moran_paths(10, 11, 0.0, np.array([0.0, 1.0]), 5, rng())
    with pytest.raises(ValueError):
        pg.moran_absorption(10, 3, -1.0, 5, rng())
    with pytest.raises(ValueError):
        pg.wright_fisher_paths(10, 1.5, 0.0, 3, 5, rng())


def test_bad_time_inputs():
    with pytest.raises(ValueError):
        pg.diffusion_absorption(50, 0.5, 0.0, 0.0, 10, rng(1))
    with pytest.raises(ValueError):
        pg.diffusion_paths(50, 0.5, 0.0, 1.0, -0.1, 10, rng(1))
    with pytest.raises(ValueError):
        pg.wright_fisher_paths(50, 0.5, 0.0, -1, 10, rng(1))

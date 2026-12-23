import numpy as np
import pytest

from popgensim import theory


def test_moran_fixation_neutral_and_boundaries():
    assert theory.moran_fixation_probability(20, 5, 0.0) == pytest.approx(0.25)
    assert theory.moran_fixation_probability(20, 0, 0.1) == 0.0
    assert theory.moran_fixation_probability(20, 20, 0.1) == pytest.approx(1.0)


def test_moran_fixation_continuous_in_s():
    assert theory.moran_fixation_probability(50, 7, 1e-9) == pytest.approx(7 / 50, rel=1e-6)


def test_moran_fixation_satisfies_harmonic_equation():
    # P(i) (r + 1) = r P(i+1) + P(i-1) for the embedded chain with r = 1 + s
    N, s = 30, 0.07
    P = np.array([theory.moran_fixation_probability(N, i, s) for i in range(N + 1)])
    r = 1 + s
    lhs = P[1:-1] * (r + 1)
    rhs = r * P[2:] + P[:-2]
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12)


def test_kimura_limits():
    assert theory.kimura_fixation_probability(100, 0.3, 0.0) == 0.3
    assert theory.kimura_fixation_probability(100, 0.3, 1e-12) == pytest.approx(0.3, rel=1e-6)
    # strong selection: a single new mutant fixes with probability about 2s
    N, s = 10_000, 0.01
    assert theory.kimura_fixation_probability(N, 1 / N, s) == pytest.approx(2 * s, rel=0.02)


def test_moran_kimura_agree_with_halved_size():
    # Moran with these rates has diffusion variance 2x(1-x)/N, i.e. effective size N/2
    N, s = 400, 0.01
    m = theory.moran_fixation_probability(N, 40, s)
    k = theory.kimura_fixation_probability(N // 2, 0.1, s)
    assert m == pytest.approx(k, rel=0.01)


def test_invalid_input():
    with pytest.raises(ValueError):
        theory.moran_fixation_probability(10, 11, 0.0)


def test_heterozygosity_formulas_at_zero():
    assert theory.moran_expected_heterozygosity(10, 0.5, 0.0) == pytest.approx(0.25)
    assert theory.wf_expected_heterozygosity(10, 0.5, 0) == pytest.approx(0.25)


def test_no_overflow_for_strong_negative_selection():
    p = theory.moran_fixation_probability(1000, 500, -0.9)
    assert np.isfinite(p) and 0.0 <= p < 1e-100
    k = theory.kimura_fixation_probability(10_000, 0.5, -0.5)
    assert np.isfinite(k) and 0.0 <= k < 1e-100
    # strong positive selection stays finite too
    assert theory.moran_fixation_probability(1000, 1, 5.0) == pytest.approx(1 - 1 / 6, rel=1e-9)


def test_both_branches_agree_near_zero():
    a = theory.moran_fixation_probability(60, 13, 1e-7)
    b = theory.moran_fixation_probability(60, 13, -1e-7)
    assert a == pytest.approx(13 / 60, rel=1e-5) and b == pytest.approx(13 / 60, rel=1e-5)


def test_s_at_most_minus_one_rejected():
    with pytest.raises(ValueError):
        theory.moran_fixation_probability(10, 3, -1.0)


def test_theory_input_checks():
    with pytest.raises(ValueError):
        theory.moran_fixation_probability(0, 0, 0.1)
    with pytest.raises(ValueError):
        theory.moran_fixation_probability(10, 2.5, 0.1)
    with pytest.raises(ValueError):
        theory.moran_expected_heterozygosity(10, 1.7, 1)
    with pytest.raises(ValueError):
        theory.neutral_mean_absorption_time(50, 1.5)

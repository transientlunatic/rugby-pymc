import numpy as np
import pandas as pd
import pytest

from rugby_ranking.model import marginal


def test_decompositions():
    assert set(marginal.decompositions(10)) == {(2, 0, 0), (1, 1, 1)}
    assert marginal.decompositions(7) == ((1, 1, 0),)
    assert marginal.decompositions(4) == ()
    assert marginal.decompositions(10, min_kicks=1) == ((1, 1, 1),)
    for score in range(5, 80):
        assert all(5 * t + 2 * c + 3 * k == score and c <= t for t, c, k in marginal.decompositions(score))


def test_likelihood_sums_over_ways():
    """The model's log likelihood equals the sum of the probabilities of each way of scoring."""
    from scipy.stats import binom, poisson

    rows = pd.DataFrame([dict(team="A", opponent="B", season="2001", is_home=True, score=10,
                              tries=np.nan, conversions=np.nan, kicks=np.nan)])
    model = marginal.build(marginal.prepare(pd.concat([rows, rows.assign(season="2002")])))
    point = model.initial_point()
    outputs = model.replace_rvs_by_values([model["log_try"], model["log_kick"], model["conversion"]])
    lt, lk, conv = model.compile_fn(outputs, inputs=model.value_vars, on_unused_input="ignore")(point)
    p = 1 / (1 + np.exp(-conv))
    expected = sum(np.log(sum(
        poisson.pmf(t, np.exp(lt[j])) * binom.pmf(c, t, p) * poisson.pmf(k, np.exp(lk[j]))
        for t, c, k in marginal.decompositions(10))) for j in range(2))
    total = model.replace_rvs_by_values(model.potentials)[0]
    assert model.compile_fn(total, inputs=model.value_vars, on_unused_input="ignore")(point) == pytest.approx(expected)


def test_unreachable_score_raises():
    rows = pd.DataFrame([dict(team="A", opponent="B", season="2001", is_home=True, score=4,
                              tries=np.nan, conversions=np.nan, kicks=np.nan)])
    with pytest.raises(ValueError):
        marginal.prepare(rows)

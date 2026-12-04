"""Descriptive summaries computed on small known cases."""
import pandas as pd

from src.evaluation.summaries import cumulative_incidence, incidence_at, wilson_ci


def test_wilson_contains_proportion():
    lo, hi = wilson_ci(8, 10)
    assert lo < 0.8 < hi and 0 <= lo and hi <= 1


def test_cumulative_incidence_no_censoring():
    # 4 patients, events at 1, 2, 3 and one still event-free at 4 -> 75% at time 3
    ci = cumulative_incidence(pd.Series([1, 2, 3, 4]), pd.Series([1, 1, 1, 0]))
    assert abs(incidence_at(ci, 3).cum_incidence - 0.75) < 1e-9


def test_cumulative_incidence_with_censoring():
    # censored at 1.5 leaves 2 at risk at time 2 -> 1 - (3/4)*(1/2) = 0.625
    ci = cumulative_incidence(pd.Series([1, 1.5, 2, 3]), pd.Series([1, 0, 1, 0]))
    assert abs(incidence_at(ci, 2).cum_incidence - 0.625) < 1e-9

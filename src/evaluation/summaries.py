"""
Descriptive summaries of outcomes and predictions:
- observed proportions with 95% confidence intervals (Wilson)
- cumulative incidence of escalation over time (1 - Kaplan-Meier), which uses censored patients
- predicted probability per patient, averaged over the cross-validation repeats
"""
import numpy as np
import pandas as pd


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n (Wilson method, works for small n and 0% / 100%)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion_table(df: pd.DataFrame, outcomes: list, by: str | None = None) -> pd.DataFrame:
    """% of patients reaching each binary outcome (missing values excluded), with 95% CI."""
    groups = [("All", df)] if by is None else [("All", df)] + list(df.groupby(by))
    rows = []
    for g, d in groups:
        for o in outcomes:
            s = d[o].dropna()
            k, n = int(s.sum()), len(s)
            lo, hi = wilson_ci(k, n)
            rows.append({"group": g, "outcome": o, "n": n, "events": k,
                         "pct": 100 * k / n if n else np.nan, "ci_low": 100 * lo, "ci_high": 100 * hi})
    return pd.DataFrame(rows)


def cumulative_incidence(time: pd.Series, event: pd.Series) -> pd.DataFrame:
    """
    Cumulative incidence of the event over time = 1 - Kaplan-Meier survival.
    Censored patients count while they are followed, so no patient is thrown away.
    Returns one row per event time, with a 95% CI (Greenwood).
    """
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    rows = [{"time": 0.0, "at_risk": len(t), "cum_incidence": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
    surv, var_sum = 1.0, 0.0
    for ti in np.unique(t[e == 1]):
        at_risk = int((t >= ti).sum())
        d = int(((t == ti) & (e == 1)).sum())
        surv *= 1 - d / at_risk
        if at_risk > d:
            var_sum += d / (at_risk * (at_risk - d))
        se = surv * np.sqrt(var_sum)
        rows.append({"time": ti, "at_risk": at_risk, "cum_incidence": 1 - surv,
                     "ci_low": max(0.0, 1 - surv - 1.96 * se), "ci_high": min(1.0, 1 - surv + 1.96 * se)})
    return pd.DataFrame(rows)


def incidence_at(ci: pd.DataFrame, t: float) -> pd.Series:
    """Cumulative incidence (and CI) at time t, read from the step curve."""
    return ci[ci.time <= t].iloc[-1]


def oof_mean_prediction(preds: pd.DataFrame) -> pd.Series:
    """Out-of-fold predicted probability per row, averaged over the CV repeats.
    Each value comes from models that never saw that patient."""
    return preds.groupby("row").p.mean().sort_index()

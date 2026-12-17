"""
Model 1 outcome: therapeutic escalation after a topical-treatment episode.

Event (primary)     = first initiation of systemic therapy after T0
                      (conventional systemic, targeted synthetic or biologic).
Event (sensitivity) = first initiation of phototherapy OR systemic therapy after T0.
Time    = days from T0 to the event, or to the last visit (censored).
Horizon = binary escalation within 6 / 12 months; missing (NaN) if censored before
          the horizon without an event (not enough follow-up to know).
"""
import numpy as np
import pandas as pd

from src.config import params
from src.data.treatments import systemic_categories


def compute_escalation(tables: dict, cohort: pd.DataFrame,
                       phototherapy_counts: bool | None = None) -> pd.DataFrame:
    P = params()["model1"]
    if phototherapy_counts is None:
        phototherapy_counts = P["phototherapy_counts_as_escalation"]
    event_cats = systemic_categories() + (["phototherapy"] if phototherapy_counts else [])
    t, v = tables["treatments"], tables["visits"]
    last_visit = v.groupby("patient_id").visit_date.max()
    rows = []
    for c in cohort.itertuples(index=False):
        later = t[(t.patient_id == c.patient_id) & (t.start_date > c.t0) & (t.category.isin(event_cats))]
        if len(later):
            first = later.sort_values("start_date").iloc[0]
            rows.append({"patient_id": c.patient_id, "event": 1,
                         "time_days": (first.start_date - c.t0).days,
                         "escalation_drug": first.drug, "escalation_class": first.drug_class,
                         "escalation_category": first.category})
        else:
            end = last_visit.get(c.patient_id, c.t0)
            rows.append({"patient_id": c.patient_id, "event": 0,
                         "time_days": (end - c.t0).days,
                         "escalation_drug": None, "escalation_class": None,
                         "escalation_category": None})
    out = pd.DataFrame(rows, columns=["patient_id", "event", "time_days", "escalation_drug",
                                      "escalation_class", "escalation_category"])
    for h in P["horizons_days"]:
        out[f"escalation_{h}d"] = np.where(
            (out.event == 1) & (out.time_days <= h), 1.0,
            np.where(out.time_days >= h, 0.0, np.nan))
    return out

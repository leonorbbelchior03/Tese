"""
Study populations and reference date T0 for each model.

Model 1: patients with a documented topical-treatment episode and NO ongoing systemic
         therapy at its start date. T0 = start of that topical episode (the first eligible
         one per patient). Previous systemic exposure is NOT a reason for exclusion: it is
         kept as a baseline predictor. Optional restricted analysis: systemic-naive only.
Model 2: every initiation of systemic therapy (conventional systemic, targeted synthetic
         or biologic), except historical episodes (is_history=True) that have no follow-up
         data. T0 = start date of the episode. One patient can contribute several episodes
         (so CV must be grouped by patient).
"""
import pandas as pd

from src.config import params
from src.data.treatments import systemic_categories


def _ongoing_systemic(t_pat: pd.DataFrame, date: pd.Timestamp) -> bool:
    s = t_pat[t_pat.category.isin(systemic_categories())]
    return bool(((s.start_date <= date) & (s.end_date.isna() | (s.end_date > date))).any())


def _previous_systemic(t_pat: pd.DataFrame, date: pd.Timestamp) -> bool:
    s = t_pat[t_pat.category.isin(systemic_categories())]
    return bool((s.start_date < date).any())


def model1_cohort(tables: dict, systemic_naive_only: bool | None = None) -> pd.DataFrame:
    if systemic_naive_only is None:
        systemic_naive_only = params()["model1"]["systemic_naive_only"]
    t = tables["treatments"].sort_values(["patient_id", "start_date"])
    rows = []
    for pid, tp in t.groupby("patient_id"):
        for ep in tp[tp.category == "topical"].itertuples(index=False):
            if _ongoing_systemic(tp, ep.start_date):
                continue                       # not eligible: already on systemic therapy
            naive = not _previous_systemic(tp, ep.start_date)
            if systemic_naive_only and not naive:
                continue
            rows.append({"patient_id": pid, "episode_id": ep.episode_id, "t0": ep.start_date,
                         "systemic_naive": naive})
            break                              # first eligible episode only
    return pd.DataFrame(rows, columns=["patient_id", "episode_id", "t0", "systemic_naive"])


def model2_cohort(tables: dict) -> pd.DataFrame:
    t = tables["treatments"]
    c = t[t.category.isin(systemic_categories())].copy()
    if "is_history" in c:      # episodes known only from history have no follow-up data
        c = c[~c.is_history.fillna(False).astype(bool)]
    c["t0"] = c["start_date"]
    return c[["patient_id", "episode_id", "drug", "drug_class", "category", "t0",
              "end_date", "stop_reason"]].reset_index(drop=True)

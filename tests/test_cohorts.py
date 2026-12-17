"""Population rules of Model 1 and the escalation / discontinuation rules, on small known cases."""
import pandas as pd

from src.data.cohorts import model1_cohort
from src.data.standardize import standardize
from src.outcomes.escalation import compute_escalation

D = pd.Timestamp


def _tables(treatments):
    pids = sorted({t["patient_id"] for t in treatments})
    return standardize({
        "patients": pd.DataFrame([{"patient_id": p, "sex": "F", "birth_year": 1980, "onset_age": 20.0,
                                   "family_history": False, "bmi": 25.0} for p in pids]),
        "visits": pd.DataFrame([{"patient_id": p, "visit_date": D("2023-06-01"), "pasi": 5.0, "bsa": 5.0,
                                 "dlqi": 5.0, "difficult_sites": False} for p in pids]),
        "treatments": pd.DataFrame([{"end_date": pd.NaT, "stop_reason": None, **t} for t in treatments]),
        "comorbidities": pd.DataFrame(columns=["patient_id", "condition", "diagnosis_date"]),
    })


def tx(pid, ep, cat, start, end=pd.NaT, cls=None):
    return {"patient_id": pid, "episode_id": ep, "drug": cat, "drug_class": cls or cat,
            "category": cat, "start_date": D(start), "end_date": end if pd.isna(end) else D(end)}


T = _tables([
    tx("A", 1, "topical", "2022-01-01"),                                            # simple topical start
    tx("B", 1, "conventional_systemic", "2020-01-01", "2020-06-01"),                # previous systemic, stopped
    tx("B", 2, "topical", "2022-01-01"),
    tx("C", 1, "biologic", "2022-01-01", cls="anti_il17"),                          # topical add-on DURING biologic
    tx("C", 2, "topical", "2022-02-01"),
    tx("D", 1, "topical", "2022-01-01"),                                            # phototherapy, then systemic
    tx("D", 2, "phototherapy", "2022-03-01", "2022-05-01"),
    tx("D", 3, "biologic", "2022-09-01", cls="anti_il23"),
])


def test_topical_during_ongoing_systemic_is_excluded():
    assert "C" not in set(model1_cohort(T, systemic_naive_only=False).patient_id)


def test_previous_systemic_is_kept_and_flagged():
    c = model1_cohort(T, systemic_naive_only=False).set_index("patient_id")
    assert "B" in c.index and not c.loc["B", "systemic_naive"] and c.loc["A", "systemic_naive"]


def test_systemic_naive_only_drops_previous_systemic():
    assert "B" not in set(model1_cohort(T, systemic_naive_only=True).patient_id)


def test_phototherapy_counts_only_in_sensitivity_analysis():
    c = model1_cohort(T, systemic_naive_only=False)
    main = compute_escalation(T, c, phototherapy_counts=False).set_index("patient_id").loc["D"]
    sens = compute_escalation(T, c, phototherapy_counts=True).set_index("patient_id").loc["D"]
    assert main.escalation_category == "biologic" and main.time_days == (D("2022-09-01") - D("2022-01-01")).days
    assert sens.escalation_category == "phototherapy" and sens.time_days == (D("2022-03-01") - D("2022-01-01")).days

"""Cross-validation groups: one group per PERSON (person_id if the loader provides it)."""
import pandas as pd


def cv_groups(patient_ids: pd.Series, patients: pd.DataFrame) -> pd.Series:
    if "person_id" in patients:
        m = patients.set_index("patient_id")["person_id"]
        return patient_ids.map(m).fillna(patient_ids)
    return patient_ids

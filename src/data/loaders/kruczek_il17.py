"""
Loader for the Polish real-world IL-17 dataset (Kruczek et al., Mendeley Data,
doi:10.17632/t8mnz5cyzy.1, CC BY 4.0).

Format: 3 Excel files (bimekizumab, ixekizumab, secukinumab), one row per patient,
two header rows in Polish. Each dose has a block of 4 columns:
PASI, BSA, DLQI, adverse events. Block positions and weeks are in configs/datasets.yaml.

Decisions made here (to report in the thesis):
- Calendar dates are not used for visits: each patient's visits are placed at
  week 0, 4, 8... after a common reference date (the real start dates have mixed
  formats and some invalid values). Only relative time matters for the outcomes.
- Non-numeric cells ("x", "brak danych" = no data, comments) -> missing.
- Each Excel row is one patient (initials are not unique). Possible duplicates are
  listed by possible_duplicates() for manual checking; confirmed ones go to
  exclude_rows in datasets.yaml.
- "Prior biologic = yes" is stored as a historical treatment episode (is_history=True),
  so it counts as a previous biologic but is never a Model 2 episode.
- No end dates / stop reasons are available: missing later visits do NOT mean the
  treatment was stopped (data collection may simply have ended).
"""
import numpy as np
import pandas as pd

from src.config import ROOT, datasets, params
from src.data.standardize import standardize

REF = pd.Timestamp("2020-01-01")
CLASS = "anti_il17"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def read_raw(cfg: dict | None = None) -> pd.DataFrame:
    """All rows from the 3 files, with the drug and the Excel row number."""
    cfg = cfg or datasets()["kruczek_il17"]
    folder = ROOT / cfg["folder"]
    frames = []
    for drug, spec in cfg["files"].items():
        f = folder / spec["file"]
        if not f.exists():
            raise FileNotFoundError(f"File not found: {f}\nPut the 3 Mendeley Excel files in {folder}")
        d = pd.read_excel(f, header=None).iloc[cfg["header_rows"]:]
        d = d[d[cfg["columns"]["initials"]].notna()].copy()
        d["drug"] = drug
        d["excel_row"] = d.index + 1          # row number as shown in Excel
        d["row_id"] = drug + "_" + d["excel_row"].astype(str)
        d.attrs["visits"] = spec["visits"]
        frames.append(d)
    return frames


def load(cfg: dict | None = None) -> dict:
    cfg = cfg or datasets()["kruczek_il17"]
    C = cfg["columns"]
    exclude = set(cfg.get("exclude_rows") or [])
    person = {}
    for grp in cfg.get("same_person") or []:
        for rid in grp:
            person[rid] = "person_" + grp[0]
    patients, visits, treatments, comorb = [], [], [], []

    for d in read_raw(cfg):
        spec_visits = d.attrs["visits"]
        for _, r in d.iterrows():
            if r.row_id in exclude:
                continue
            pid = r.row_id
            age = _num(pd.Series([r[C["age"]]])).iloc[0]
            dur = _num(pd.Series([r[C["disease_duration"]]])).iloc[0]
            bmi = _num(pd.Series([r[C["bmi"]]])).iloc[0]
            if pd.isna(bmi):
                w, h = _num(pd.Series([r[C["weight_kg"]]])).iloc[0], _num(pd.Series([r[C["height_m"]]])).iloc[0]
                bmi = w / h ** 2 if pd.notna(w) and pd.notna(h) and h > 0 else np.nan
            patients.append({
                "patient_id": pid,
                "sex": cfg["sex_map"].get(int(r[C["sex"]])) if pd.notna(r[C["sex"]]) else None,
                "birth_year": int(REF.year - age) if pd.notna(age) else REF.year - 45,
                "onset_age": age - dur if pd.notna(age) and pd.notna(dur) else np.nan,
                "family_history": pd.NA,
                "bmi": round(float(bmi), 2) if pd.notna(bmi) else np.nan,
                "person_id": person.get(pid, pid),   # used as the CV group
            })
            for col, week in spec_visits.items():
                pasi, bsa, dlqi = (_num(pd.Series([r[col + k]])).iloc[0] for k in range(3))
                if pd.isna(pasi) and pd.isna(bsa) and pd.isna(dlqi):
                    continue
                visits.append({"patient_id": pid, "visit_date": REF + pd.Timedelta(weeks=week),
                               "pasi": pasi, "bsa": bsa, "dlqi": dlqi, "difficult_sites": pd.NA})
            treatments.append({"patient_id": pid, "episode_id": 2, "drug": r.drug, "drug_class": CLASS,
                               "category": params()["categories"][CLASS], "start_date": REF,
                               "end_date": pd.NaT, "stop_reason": None, "is_history": False})
            if _num(pd.Series([r[C["prior_biologic"]]])).iloc[0] == 1:
                treatments.append({"patient_id": pid, "episode_id": 1, "drug": "previous_biologic",
                                   "drug_class": "biologic_unspecified", "category": "biologic",
                                   "start_date": REF - pd.Timedelta(days=365),
                                   "end_date": REF - pd.Timedelta(days=1), "stop_reason": "other",
                                   "is_history": True})
            if _num(pd.Series([r[C["psa"]]])).iloc[0] == 1:
                comorb.append({"patient_id": pid, "condition": "psoriatic_arthritis", "diagnosis_date": REF})

    return standardize({
        "patients": pd.DataFrame(patients),
        "visits": pd.DataFrame(visits).sort_values(["patient_id", "visit_date"]).reset_index(drop=True),
        "treatments": pd.DataFrame(treatments).sort_values(["patient_id", "episode_id"]).reset_index(drop=True),
        "comorbidities": pd.DataFrame(comorb, columns=["patient_id", "condition", "diagnosis_date"]),
    })


def possible_duplicates(cfg: dict | None = None) -> pd.DataFrame:
    """Rows with the same initials and sex and similar height (+/- 3 cm): check by hand."""
    cfg = cfg or datasets()["kruczek_il17"]
    C = cfg["columns"]
    rows = pd.concat([d[["row_id", "drug", C["initials"], C["sex"], C["age"], C["weight_kg"],
                         C["height_m"], C["start_date"], C["disease_duration"]]] for d in read_raw(cfg)])
    rows.columns = ["row_id", "drug", "initials", "sex", "age", "weight", "height", "start_date", "disease_duration"]
    rows["initials"] = rows.initials.astype(str).str.strip(" .")
    rows["height"] = _num(rows.height)
    pairs = []
    for _, g in rows.groupby(["initials", "sex"]):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if abs(g.height[i] - g.height[j]) <= 0.03:
                    pairs.append(pd.concat([g.iloc[[i]], g.iloc[[j]]]).assign(pair=f"{g.row_id[i]} / {g.row_id[j]}"))
    return pd.concat(pairs, ignore_index=True) if pairs else rows.iloc[0:0]

"""Treatment categories (topical, phototherapy, conventional systemic, targeted synthetic, biologic)."""
from src.config import params


def category_of(drug_class: str) -> str:
    """Category of a drug class, as defined in configs/params.yaml -> categories."""
    return params()["categories"][drug_class]


def systemic_categories() -> list:
    return list(params()["systemic_categories"])

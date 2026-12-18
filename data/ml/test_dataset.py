"""
Sanity tests for the synthetic dataset (Member 3, Step 1).
Run from repo root:  pytest data/ml/test_dataset.py -q
(Generate the data first:  python data/ml/generate_dataset.py)
"""
import re
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
LABELS = ["product_defect", "refund_dispute", "ecommerce", "banking_payment", "cyber_fraud",
          "insurance", "telecom", "travel", "education_service", "other"]
COLUMNS = ["id", "complaint_text"] + LABELS + ["source", "template_family"]


@pytest.fixture(scope="module")
def data():
    names = ["train", "val", "test", "hand_verified_test"]
    for n in names:
        assert (HERE / f"{n}.csv").exists(), f"{n}.csv missing: run generate_dataset.py first"
    return {n: pd.read_csv(HERE / f"{n}.csv") for n in names}


def test_columns_present(data):
    for name, df in data.items():
        assert list(df.columns[:len(COLUMNS)]) == COLUMNS, name


def test_label_values_are_binary_and_every_row_has_a_label(data):
    for name, df in data.items():
        assert df[LABELS].isin([0, 1]).all().all(), name
        assert (df[LABELS].sum(axis=1) >= 1).all(), f"row without label in {name}"


def test_all_rows_marked_synthetic(data):
    for name, df in data.items():
        assert (df["source"] == "synthetic").all(), name


def test_at_least_120_examples_per_label(data):
    main = pd.concat([data["train"], data["val"], data["test"]])
    for lb in LABELS:
        assert main[lb].sum() >= 120, f"{lb} has only {main[lb].sum()}"


def test_multilabel_composites_exist(data):
    main = pd.concat([data["train"], data["val"], data["test"]])
    combo = lambda a, b: ((main[a] == 1) & (main[b] == 1)).sum()
    assert combo("cyber_fraud", "banking_payment") > 0
    triple = ((main["product_defect"] == 1) & (main["refund_dispute"] == 1) & (main["ecommerce"] == 1)).sum()
    assert triple > 0
    single_insurance = ((main["insurance"] == 1) & (main[LABELS].sum(axis=1) == 1)).sum()
    single_telecom = ((main["telecom"] == 1) & (main[LABELS].sum(axis=1) == 1)).sum()
    assert single_insurance > 0 and single_telecom > 0


def test_no_template_family_leakage(data):
    fams = {n: set(df["template_family"]) for n, df in data.items()}
    names = list(fams)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (fams[names[i]] & fams[names[j]]), f"{names[i]} and {names[j]} share a family"


def test_no_identical_text_across_splits(data):
    seen = {}
    for name, df in data.items():
        for t in df["complaint_text"].str.lower().str.strip():
            assert t not in seen or seen[t] == name, f"duplicate text across {seen[t]} and {name}"
            seen[t] = name


def test_no_duplicate_ids(data):
    ids = pd.concat([df["id"] for df in data.values()])
    assert ids.is_unique


def test_hand_verified_set_has_150_rows_and_verified_column(data):
    hv = data["hand_verified_test"]
    assert len(hv) == 150
    assert "verified" in hv.columns


def test_no_pii_like_long_digit_runs(data):
    """Dataset must not contain phone/Aadhaar/card-like numbers (10+ digits)."""
    for name, df in data.items():
        for t in df["complaint_text"]:
            assert not re.search(r"\d{10,}", t.replace(",", "")), f"{name}: {t}"


def test_texts_not_empty_and_reasonable_length(data):
    for name, df in data.items():
        lens = df["complaint_text"].str.len()
        assert (lens > 20).all(), name
        assert (lens < 600).all(), name

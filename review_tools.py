#!/usr/bin/env python3
"""
Rightsly | Member 3 | Helper for the blind review of hand_verified_test.csv

Step A  (make a blind sheet: text only, empty label columns):
    python data\\ml\\review_tools.py make
    -> creates data/ml/hv_review_blind.csv

Step B  (open hv_review_blind.csv in Excel/VS Code, read each complaint, put 1 under
         every label that applies, leave the rest empty, SAVE AS CSV (UTF-8)).

Step C  (compare your answers with the generated labels, report only):
    python data\\ml\\review_tools.py apply
    -> prints agreement, writes data/ml/hv_disagreements.csv (discuss these with reviewer B)

Step D  (after you and reviewer B settle each disagreement, edit the 'final' columns
         in hv_disagreements.csv if needed, then write the result back):
    python data\\ml\\review_tools.py apply --write
    -> updates hand_verified_test.csv: fixes labels and fills the 'verified' column
       ('yes' = reviewer agreed with generated labels, 'corrected' = labels changed)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LABELS = ["product_defect", "refund_dispute", "ecommerce", "banking_payment", "cyber_fraud",
          "insurance", "telecom", "travel", "education_service", "other"]
HV = HERE / "hand_verified_test.csv"
BLIND = HERE / "hv_review_blind.csv"
DIS = HERE / "hv_disagreements.csv"


def make():
    hv = pd.read_csv(HV)
    blind = hv[["id", "complaint_text"]].copy()
    for lb in LABELS:
        blind[lb] = ""
    blind.to_csv(BLIND, index=False, encoding="utf-8-sig")
    print(f"Wrote {BLIND} ({len(blind)} rows). Put 1 under each label that applies, then save as CSV.")


def read_reviewer():
    df = pd.read_csv(BLIND, encoding="utf-8-sig")
    for lb in LABELS:
        df[lb] = pd.to_numeric(df[lb], errors="coerce").fillna(0).astype(int)
        if not df[lb].isin([0, 1]).all():
            sys.exit(f"Column {lb} must contain only 1 or empty.")
    empty = df[df[LABELS].sum(axis=1) == 0]
    if len(empty):
        sys.exit(f"{len(empty)} rows have no label yet (first id: {empty.iloc[0]['id']}). "
                 "Every complaint needs at least one label (use 'other' if nothing fits).")
    return df


def names(row, cols):
    return ", ".join(lb for lb, v in zip(LABELS, row[cols]) if v == 1)


def apply(write):
    hv = pd.read_csv(HV)
    rev = read_reviewer().set_index("id")
    hv = hv.set_index("id")
    if set(hv.index) != set(rev.index):
        sys.exit("The ids in the blind sheet do not match hand_verified_test.csv.")
    rev = rev.loc[hv.index]

    diff_mask = (hv[LABELS].values != rev[LABELS].values).any(axis=1)
    n, d = len(hv), int(diff_mask.sum())
    print(f"Rows reviewed: {n}")
    print(f"Agreement (row level): {n - d}/{n} = {100 * (n - d) / n:.1f}%")
    print(f"Disagreements: {d}")

    # Per-label disagreement counts help the error discussion in the report
    per = {lb: int((hv[lb] != rev[lb]).sum()) for lb in LABELS if (hv[lb] != rev[lb]).any()}
    if per:
        print("Disagreements per label:", per)

    # Build the disagreement file; 'final_*' columns start as the reviewer's labels
    if d:
        out = pd.DataFrame({"id": hv.index[diff_mask], "complaint_text": hv.loc[diff_mask, "complaint_text"].values})
        out["generated_labels"] = [names(hv.loc[i], LABELS) for i in out["id"]]
        out["reviewer_labels"] = [names(rev.loc[i], LABELS) for i in out["id"]]
        for lb in LABELS:
            out[f"final_{lb}"] = rev.loc[out["id"], lb].values
        if DIS.exists() and write:
            # use the (possibly hand-edited) final decisions
            out = pd.read_csv(DIS, encoding="utf-8-sig")
        else:
            out.to_csv(DIS, index=False, encoding="utf-8-sig")
            print(f"Wrote {DIS}. Discuss each row with reviewer B; edit the final_* columns if you decide differently.")
    else:
        out = pd.DataFrame()

    if not write:
        print("Report only. Run again with --write to update hand_verified_test.csv.")
        return

    final = rev[LABELS].copy()
    if len(out):
        for _, r in out.iterrows():
            final.loc[r["id"], LABELS] = [int(r[f"final_{lb}"]) for lb in LABELS]
    if (final.sum(axis=1) == 0).any():
        sys.exit("Some final decisions have no label. Fix the final_* columns.")

    changed = (hv[LABELS].values != final[LABELS].values).any(axis=1)
    hv[LABELS] = final[LABELS].values
    hv["verified"] = ["corrected" if c else "yes" for c in changed]
    hv.reset_index().to_csv(HV, index=False, encoding="utf-8")
    print(f"Updated {HV}: {int(changed.sum())} rows corrected, {int((~changed).sum())} confirmed.")
    print("Put these two numbers in your evaluation report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "apply"])
    ap.add_argument("--write", action="store_true", help="apply: write final labels back to hand_verified_test.csv")
    a = ap.parse_args()
    make() if a.cmd == "make" else apply(a.write)

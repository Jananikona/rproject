# data/ml: Rightsly synthetic complaint dataset (Member 3)

**All data here is SYNTHETIC** (template-generated, fictional company names). It is not real citizen data.

## Contents
| File | What it is |
|---|---|
| `generate_dataset.py` | Generator (seeded, reproducible). Splits by `template_family` so there is no leakage |
| `train.csv`, `val.csv`, `test.csv` | Main splits (1040 / 570 / 570 rows) |
| `hand_verified_test.csv` | 150-row test set from different templates. Becomes "hand-verified" only after the blind review |
| `all_main.csv` | train + val + test with a `split` column |
| `LABELLING_GUIDELINES.md` | How each of the 10 labels must be assigned |
| `DATASHEET.md` | Dataset datasheet: method, counts, limitations |
| `review_tools.py` | Helper for the blind review of the hand-verified set |
| `test_dataset.py` | pytest sanity checks for the data |
| `requirements.txt` | Packages needed for this folder |

## Quick start (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r data\ml\requirements.txt
python data\ml\generate_dataset.py
pytest data\ml\test_dataset.py -q
```

## Warning
Do NOT re-run `generate_dataset.py` after the hand-verified review is finished. It regenerates
`hand_verified_test.csv` and would overwrite the reviewed labels.

## Labels (fixed)
product_defect, refund_dispute, ecommerce, banking_payment, cyber_fraud, insurance, telecom, travel, education_service, other

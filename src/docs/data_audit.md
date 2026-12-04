
# CYP3A4 Dataset Audit

## Dataset Information

- Dataset: CYP3A4_Veith
- Source: Therapeutics Data Commons (TDC)
- Total records: 12,328
- Input feature: SMILES
- Target: Y (binary classification)

## Initial Quality Assessment

| Parameter | Result |
|---|---:|
| Total records | 12,328 |
| Valid SMILES | 12,328 |
| Invalid SMILES | 0 |
| Missing SMILES | 0 |
| Missing labels | 0 |
| Unique canonical structures | 12,328 |
| Exact duplicate rows | 0 |
| Canonical duplicate groups | 0 |
| Conflicting-label groups | 0 |

## Target Distribution

| Label | Count | Percentage |
|---|---:|---:|
| 0 | 7,218 | 58.56% |
| 1 | 5,110 | 41.44% |

## Initial Observations

- All records contain valid SMILES according to RDKit.
- No missing values were detected.
- No duplicate structures were detected using the
  initial RDKit canonical SMILES comparison.
- Both target classes are reasonably represented.

## Limitations of This Audit

The initial canonicalization check does not cover
all possible chemical standardization operations,
such as salt removal, tautomer normalization and
parent-compound standardization.

The biological interpretation of numeric target
labels will be verified against the dataset source
before model development.

## Audit Script

The audit was performed using:

`src/data_audit.py`

## Dataset Source

https://tdcommons.ai/single_pred_tasks/adme/

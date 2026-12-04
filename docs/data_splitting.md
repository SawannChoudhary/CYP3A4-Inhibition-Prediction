
# Data Splitting Strategy

## Objective

Two independent data-splitting strategies were implemented
to evaluate CYP3A4 inhibition prediction models.

## 1. Random Stratified Split

A stratified random split was performed using a
70:15:15 training, validation and testing ratio.

| Subset | Compounds | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training | 8629 | 5052 | 3577 |
| Validation | 1849 | 1083 | 766 |
| Testing | 1850 | 1083 | 767 |

## 2. Scaffold-Based Split

Bemis-Murcko scaffolds were generated using RDKit.
Scaffold groups were separated across training,
validation and testing subsets.

| Subset | Compounds | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training | 8555 | 4976 | 3579 |
| Validation | 1832 | 1065 | 767 |
| Testing | 1941 | 1177 | 764 |

## Validation

- All 12,328 records were assigned.
- Both classes were represented in every subset.
- No scaffold overlap was detected between subsets.
- Random splitting preserved class proportions closely.
- Scaffold splitting produced a modest difference in
  class distribution.

## Implementation

Script: `src/data_splitting.py`

Random seed: 42

The split assignments can be regenerated using the
same script and random seed.

## Rationale

Random splitting provides a conventional baseline
evaluation, whereas scaffold splitting examines
generalization to chemical scaffolds not represented
in the corresponding training set.

The two evaluation strategies will be compared
during model evaluation.

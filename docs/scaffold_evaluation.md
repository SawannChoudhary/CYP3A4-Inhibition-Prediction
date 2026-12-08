# Scaffold-Based Model Evaluation

## 1. Objective

Evaluate whether CYP3A4 inhibition prediction models
generalize to molecular structures with scaffolds that
were not represented during model training.

A scaffold-based split was used to reduce structural
similarity leakage between training, validation and test
partitions.

## 2. Dataset partitioning

| Partition | Compounds |
|---|---:|
| Training | 8,555 |
| Validation | 1,832 |
| Test | 1,941 |

The final test partition contained 964 distinct scaffolds.

The three partitions had no overlapping scaffold IDs.

## 3. Molecular representation

Each molecule was represented using:

- 2,048 Morgan fingerprint features
- 7 molecular descriptors
- Total: 2,055 molecular features

Descriptors:
- Molecular weight
- LogP
- TPSA
- Hydrogen bond donors
- Hydrogen bond acceptors
- Rotatable bonds
- Aromatic rings

## 4. Model selection

Three classifiers were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Hyperparameter optimization was conducted using
five-fold StratifiedGroupKFold cross-validation.

Scaffold IDs were used as groups to prevent the same
scaffold from appearing in both the training and
validation folds within a CV iteration.

The best model configuration for each algorithm was
selected using mean cross-validation ROC-AUC.

The scaffold validation partition was subsequently
used for model comparison.

XGBoost achieved the highest validation ROC-AUC of
0.8833 and was selected as the primary model before
final test evaluation.

## 5. Final scaffold test performance

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Accuracy | 0.8197 | 0.8156 | 0.8357 |
| Balanced accuracy | 0.8100 | 0.7962 | 0.8176 |
| Precision | 0.7745 | 0.8021 | 0.8296 |
| Recall | 0.7644 | 0.7055 | 0.7330 |
| Specificity | 0.8556 | 0.8870 | 0.9023 |
| F1-score | 0.7694 | 0.7507 | 0.7783 |
| ROC-AUC | 0.8970 | 0.8981 | 0.9107 |
| Average precision | 0.8487 | 0.8563 | 0.8729 |
| MCC | 0.6214 | 0.6084 | 0.6517 |

## 6. Primary model

XGBoost achieved the best overall test performance.

Key results:

- Accuracy: 0.8357
- ROC-AUC: 0.9107
- Average precision: 0.8729
- F1-score: 0.7783
- MCC: 0.6517

Confusion matrix:

| | Predicted non-inhibitor | Predicted inhibitor |
|---|---:|---:|
| Actual non-inhibitor | 1062 | 115 |
| Actual inhibitor | 204 | 560 |

The model demonstrated high precision and specificity,
but its recall was lower than that of Logistic Regression.

## 7. Interpretation

The scaffold-based test evaluation provides an
assessment of model performance on compounds from
scaffolds excluded from model development.

XGBoost was the strongest overall classifier according
to ROC-AUC, average precision, F1-score and MCC.

The final test set was not used for model fitting,
hyperparameter selection or model selection.

Further analysis is required to examine:
- Prediction errors and false negatives
- Performance variability across scaffolds
- Probability calibration
- Prediction threshold selection using validation data

## 8. Limitations

The model predicts assay-defined CYP3A4 inhibition
labels and should not be interpreted as a direct
prediction of clinical drug-drug interaction risk.

Performance on unseen scaffolds does not establish
generalization to all chemical spaces or experimental
assay conditions.

# XGBoost Hyperparameter Optimization

## Experimental Setup

- Dataset: CYP3A4_Veith
- Training samples: 8,629
- Validation samples: 1,849
- Molecular features: 2,055
- Cross-validation: 5-fold StratifiedKFold
- Hyperparameter configurations: 10
- Optimization metric: ROC-AUC
- Random state: 42

## Best Hyperparameters

| Parameter | Selected value |
|---|---:|
| n_estimators | 500 |
| max_depth | 6 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 1.0 |
| min_child_weight | 1 |
| gamma | 0.3 |
| reg_lambda | 10 |

## Cross-Validation Performance

- Mean ROC-AUC: 0.9037
- Standard deviation: 0.0092

## Validation Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.8194 |
| Balanced accuracy | 0.8129 |
| Precision | 0.7857 |
| Recall | 0.7755 |
| Specificity | 0.8504 |
| F1-score | 0.7806 |
| ROC-AUC | 0.9064 |
| Average precision | 0.8814 |
| MCC | 0.6271 |

## Confusion Matrix

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 921 | 162 |
| Actual 1 | 172 | 594 |

## Interpretation

XGBoost achieved a cross-validation ROC-AUC
of 0.9037 and validation ROC-AUC of 0.9064.

It currently performs slightly better than the
optimized Random Forest model on the random
validation split.

The results are preliminary. Independent test
evaluation and scaffold-based generalization
remain necessary before selecting a final model.

## Reproducibility

Implementation: `src/xgboost_tuning.py`

Saved model: `models/XGBoost_tuned.joblib`

Hyperparameters and prediction results are
stored in `results/hyperparameter_tuning/XGBoost/`.


# Independent Test Set Evaluation

## Experimental Setup

- Dataset: CYP3A4_Veith
- Test records: 1,850
- Molecular features: 2,055
- Evaluation type: Independent random test set
- Models: Logistic Regression, Random Forest and XGBoost

The optimized models were evaluated without retraining
or hyperparameter tuning on the test data.

## Test Set Performance

| Model | Accuracy | F1-score | ROC-AUC | Average Precision | MCC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8189 | 0.7723 | 0.8945 | 0.8563 | 0.6240 |
| Random Forest | 0.8254 | 0.7842 | 0.9054 | 0.8774 | 0.6383 |
| XGBoost | 0.8292 | 0.7896 | 0.9096 | 0.8771 | 0.6464 |

## Best Performing Model

XGBoost achieved the highest independent test ROC-AUC
of 0.9096 and F1-score of 0.7896.

Its test accuracy was 82.92%.

## Interpretation

XGBoost showed the strongest overall performance
among the three evaluated classifiers.

Random Forest achieved a slightly higher Average
Precision of 0.8774 compared with XGBoost's 0.8771.

The small differences between validation and test
performance are encouraging and do not indicate
an obvious deterioration on randomly held-out data.

## Limitations

This evaluation uses a random test split.

It does not establish performance on chemically
novel scaffolds. Scaffold-based evaluation is
required to investigate that question.

These predictions represent CYP3A4 inhibition
classification based on the benchmark labels.
They do not establish clinical drug-drug interactions.

## Reproducibility

Implementation: src/test_evaluation.py

Results: results/test_evaluation/

The independent test set was not used for
model fitting or hyperparameter optimization.

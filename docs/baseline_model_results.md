
# Baseline Model Evaluation

## Experimental Setup

- Dataset: CYP3A4_Veith
- Training records: 8,629
- Validation records: 1,849
- Input features: 2,055
- Evaluation strategy: Random stratified split
- Random state: 42

## Models Evaluated

1. Dummy Classifier
2. Logistic Regression
3. Random Forest
4. Linear SVM
5. XGBoost

## Validation Results

| Model | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| XGBoost | 0.8134 | 0.7720 | 0.9018 |
| Random Forest | 0.8037 | 0.7502 | 0.8971 |
| Logistic Regression | 0.8112 | 0.7717 | 0.8853 |
| Linear SVM | 0.7858 | 0.7405 | 0.8554 |
| Dummy Classifier | 0.5857 | 0.0000 | 0.5000 |

## Initial Observations

XGBoost achieved the highest validation ROC-AUC
and F1-score among the evaluated models.

Logistic Regression produced a nearly identical
F1-score, indicating that linear classification
captures useful information from the molecular
feature representation.

Random Forest achieved higher precision but
lower recall than the other substantive models.

The Dummy Classifier provides a baseline showing
that majority-class prediction alone is insufficient.

## Limitations

These are preliminary validation results.

Hyperparameter optimization, independent test
evaluation and scaffold-based evaluation remain
to be completed.

The current results should not be interpreted as
final model performance.

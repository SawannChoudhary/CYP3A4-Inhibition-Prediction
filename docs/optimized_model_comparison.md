
# Optimized Model Comparison

## Experimental Setup

Three optimized classification models were evaluated
using the same random validation dataset.

- Dataset: CYP3A4_Veith
- Validation samples: 1,849
- Molecular features: 2,055
- Models: Logistic Regression, Random Forest, XGBoost
- Primary comparison metric: ROC-AUC

## Results

| Model | CV ROC-AUC | Accuracy | F1 | Validation ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8870 | 0.8167 | 0.7753 | 0.8937 | 0.6207 |
| Random Forest | 0.8952 | 0.8112 | 0.7702 | 0.9016 | 0.6102 |
| XGBoost | 0.9037 | 0.8194 | 0.7806 | 0.9064 | 0.6271 |

## Observations

XGBoost achieved the highest validation ROC-AUC
(0.9064), accuracy (81.94%), F1-score (0.7806)
and MCC (0.6271).

Logistic Regression achieved the highest precision
(0.7873), demonstrating competitive performance
despite its simpler model architecture.

Random Forest achieved a validation ROC-AUC of
0.9016.

## Preliminary Conclusion

XGBoost is currently the leading model based on
random validation performance.

However, the final model selection will be made
only after independent test evaluation and
chemical scaffold-based evaluation.

## Reproducibility

Implementation: src/model_comparison.py

Results: results/model_comparison/optimized_validation/

The independent test set was not used during
model optimization or this comparison.

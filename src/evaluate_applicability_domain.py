
"""
Evaluate whether applicability-domain status is associated
with differences in XGBoost test-set performance.

Uses existing saved predictions. Does not retrain the model.
"""

from pathlib import Path
import math

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

AD_FILE = (
    ROOT / "results" / "applicability_domain"
    / "applicability_domain_scores.csv"
)

PREDICTION_FILE = (
    ROOT / "results" / "scaffold_evaluation"
    / "final_test" / "scaffold_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "applicability_domain"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "applicability_domain_performance_detailed.csv"
)


def wilson_interval(successes, total, z=1.96):
    """Calculate a 95% Wilson interval for a proportion."""

    if total == 0:
        return np.nan, np.nan

    p = successes / total

    denominator = 1 + z**2 / total

    centre = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z * math.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )

    return max(0, centre - margin), min(1, centre + margin)


def evaluate_group(group):

    y_true = group["Y"].astype(int).to_numpy()

    y_pred = (
        group["XGBoost_prediction"]
        .astype(int)
        .to_numpy()
    )

    y_prob = (
        group["XGBoost_probability"]
        .astype(float)
        .to_numpy()
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    n = len(group)

    correct = int((y_true == y_pred).sum())

    ci_low, ci_high = wilson_interval(correct, n)

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_prob)
        average_precision = average_precision_score(
            y_true, y_prob
        )
    else:
        roc_auc = np.nan
        average_precision = np.nan

    return {

        "n_compounds": n,

        "Y0_count": int((y_true == 0).sum()),

        "Y1_count": int((y_true == 1).sum()),

        "Y1_prevalence": (y_true == 1).mean(),

        "accuracy": accuracy_score(y_true, y_pred),

        "accuracy_CI95_lower": ci_low,

        "accuracy_CI95_upper": ci_high,

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "specificity": specificity,

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "roc_auc": roc_auc,

        "average_precision": average_precision,

        "mcc": matthews_corrcoef(y_true, y_pred),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp),

        "mean_similarity": group[
            "max_tanimoto_to_training"
        ].mean(),

        "mean_predicted_probability": y_prob.mean(),

    }


def main():

    print("=" * 65)
    print("DETAILED APPLICABILITY-DOMAIN EVALUATION")
    print("=" * 65)

    if not AD_FILE.exists():
        raise FileNotFoundError(AD_FILE)

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(PREDICTION_FILE)

    ad = pd.read_csv(AD_FILE)

    predictions = pd.read_csv(PREDICTION_FILE)

    test_ad = ad[
        ad["split"] == "test"
    ].copy()

    merged = test_ad.merge(
        predictions[
            [
                "source_index",
                "y_true",
                "XGBoost_probability",
                "XGBoost_prediction",
            ]
        ],
        on="source_index",
        how="left",
        validate="one_to_one"
    )

    if len(merged) != 1941:
        raise ValueError(
            f"Expected 1941 test compounds, found {len(merged)}."
        )

    if merged[
        ["Y", "y_true", "XGBoost_probability",
         "XGBoost_prediction"]
    ].isna().any().any():
        raise ValueError("Missing test prediction values.")

    if not np.array_equal(
        merged["Y"].to_numpy(),
        merged["y_true"].to_numpy()
    ):
        raise ValueError("Test labels do not match.")

    print("\nTest compounds aligned:", len(merged))

    records = []

    for status, group in merged.groupby(
        "applicability_status"
    ):

        metrics = evaluate_group(group)

        metrics["applicability_status"] = status

        records.append(metrics)

    results = pd.DataFrame(records)

    results = results[
        ["applicability_status"]
        + [
            col for col in results.columns
            if col != "applicability_status"
        ]
    ]

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nPERFORMANCE BY APPLICABILITY STATUS")

    print(
        results.round(4).to_string(index=False)
    )

    print("\nOUTPUT:")
    print(OUTPUT_FILE)

    print("\nEvaluation complete.")
    print("No model retraining performed.")


if __name__ == "__main__":
    main()

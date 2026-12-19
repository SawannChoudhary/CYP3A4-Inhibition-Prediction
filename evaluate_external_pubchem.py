#!/usr/bin/env python3
"""Evaluate the locked scaffold-trained CYP3A4 model on PubChem AID 1919971.

This script performs inference only. It does not retrain, tune, recalibrate, or
change the saved model. Molecular features, fingerprint settings, scaffold-
training reference compounds, and applicability-domain threshold mirror the
project's Streamlit application.

Run from the repository root:
    python evaluate_external_pubchem.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict_compound import load_model, predict_compound  # noqa: E402

# Input files
COHORT_FILE = (
    ROOT / "results" / "external_validation" / "pubchem_AID_1919971_curation"
    / "locked_cohort" / "external_validation_primary_cohort.csv"
)
RAW_VEITH_FILE = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
SPLIT_FILE = ROOT / "data" / "processed" / "splits" / "scaffold_split.csv"
AD_METADATA_FILE = (
    ROOT / "results" / "applicability_domain" / "applicability_domain_metadata.json"
)
OUTPUT_DIR = ROOT / "results" / "external_validation" / "pubchem_AID_1919971_evaluation"

# Match app.py exactly.
FP_RADIUS = 2
FP_SIZE = 2048
FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_SIZE,
    includeChirality=True,
    useBondTypes=True,
)

EXPECTED_COHORT_SIZE = 177
EXPECTED_Y1 = 45
EXPECTED_Y0 = 132
EXPECTED_REFERENCE_COUNT = 8555
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261218

REQUIRED_COHORT_COLUMNS = {
    "PUBCHEM_SID",
    "PUBCHEM_CID",
    "PUBCHEM_EXT_DATASOURCE_SMILES",
    "external_label",
    "Phenotype",
    "PUBCHEM_ACTIVITY_OUTCOME",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_inputs_and_model() -> tuple[
    pd.DataFrame, Any, list[str], tuple, pd.DataFrame, float, dict
]:
    """Load locked external cohort, saved model and exact scaffold train references."""
    for path in [COHORT_FILE, RAW_VEITH_FILE, SPLIT_FILE, AD_METADATA_FILE]:
        if not path.exists():
            fail(f"Required file not found: {path.relative_to(ROOT)}")

    cohort = pd.read_csv(COHORT_FILE, low_memory=False)
    missing = sorted(REQUIRED_COHORT_COLUMNS - set(cohort.columns))
    if missing:
        fail(f"External cohort is missing required columns: {missing}")

    if len(cohort) != EXPECTED_COHORT_SIZE:
        fail(
            f"Expected exactly {EXPECTED_COHORT_SIZE} primary external compounds; "
            f"found {len(cohort)}. Do not evaluate an unexpected cohort."
        )
    if cohort["PUBCHEM_SID"].isna().any() or cohort["PUBCHEM_SID"].astype(str).duplicated().any():
        fail("External cohort has missing or duplicate PubChem SIDs.")

    labels = pd.to_numeric(cohort["external_label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        fail("external_label must contain only binary values 0 and 1.")
    cohort["external_label"] = labels.astype(int)
    label_counts = cohort["external_label"].value_counts().to_dict()
    if label_counts.get(1, 0) != EXPECTED_Y1 or label_counts.get(0, 0) != EXPECTED_Y0:
        fail(
            "External class counts do not match the reviewed cohort: "
            f"observed Y=1:{label_counts.get(1, 0)}, Y=0:{label_counts.get(0, 0)}."
        )

    if cohort["PUBCHEM_EXT_DATASOURCE_SMILES"].isna().any():
        fail("External cohort contains missing source SMILES.")

    phenotype = cohort["Phenotype"].astype(str).str.strip().str.casefold()
    if phenotype.eq("activator").any():
        fail("Activator phenotype rows must remain outside the primary cohort.")

    # Verify source structures can be parsed before inference.
    parsed = [Chem.MolFromSmiles(str(smi)) for smi in cohort["PUBCHEM_EXT_DATASOURCE_SMILES"]]
    invalid_positions = [i + 1 for i, mol in enumerate(parsed) if mol is None]
    if invalid_positions:
        fail(f"Invalid external SMILES at input rows: {invalid_positions[:20]}")

    model, feature_names = load_model()
    if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
        fail("Loaded model does not provide predict and predict_proba methods.")
    if list(model.classes_) != [0, 1]:
        fail(f"Expected model classes [0, 1], found {list(model.classes_)}")

    raw = pd.read_csv(RAW_VEITH_FILE, low_memory=False)
    split = pd.read_csv(SPLIT_FILE, low_memory=False)
    with AD_METADATA_FILE.open("r", encoding="utf-8") as handle:
        ad_metadata = json.load(handle)

    required_raw = {"SMILES", "Y"}
    required_split = {"source_index", "split", "Y"}
    if not required_raw.issubset(raw.columns):
        fail(f"Veith raw data must contain columns {sorted(required_raw)}")
    if not required_split.issubset(split.columns):
        fail(f"Scaffold split must contain columns {sorted(required_split)}")

    split["source_index"] = pd.to_numeric(split["source_index"], errors="raise").astype(int)
    split["Y"] = pd.to_numeric(split["Y"], errors="raise").astype(int)
    split["split"] = split["split"].astype(str).str.strip().str.lower()
    if split["source_index"].duplicated().any():
        fail("Duplicate source_index values in scaffold split file.")
    if set(split["source_index"]) != set(range(len(raw))):
        fail("Scaffold split source_index values do not exactly cover raw Veith rows.")

    split_labels = split.set_index("source_index")["Y"].reindex(range(len(raw))).to_numpy()
    raw_labels = pd.to_numeric(raw["Y"], errors="raise").astype(int).to_numpy()
    if not np.array_equal(raw_labels, split_labels):
        fail("Raw Veith labels and scaffold split labels are not aligned.")

    train_indices = sorted(split.loc[split["split"].eq("train"), "source_index"].tolist())
    expected_refs = int(ad_metadata["reference_compounds"])
    if expected_refs != EXPECTED_REFERENCE_COUNT or len(train_indices) != expected_refs:
        fail(
            f"Expected {EXPECTED_REFERENCE_COUNT} scaffold training references; "
            f"metadata={expected_refs}, split={len(train_indices)}."
        )

    reference_records = raw.iloc[train_indices][["SMILES", "Y"]].copy()
    reference_records.insert(0, "source_index", train_indices)
    reference_records = reference_records.reset_index(drop=True)

    reference_fingerprints = []
    for source_index, smiles in zip(reference_records["source_index"], reference_records["SMILES"]):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            fail(f"Invalid scaffold-training SMILES at source_index {source_index}.")
        reference_fingerprints.append(FINGERPRINT_GENERATOR.GetFingerprint(molecule))

    threshold = float(ad_metadata["operational_similarity_threshold"])
    if not 0.0 <= threshold <= 1.0:
        fail(f"Invalid applicability-domain threshold: {threshold}")

    return (
        cohort,
        model,
        feature_names,
        tuple(reference_fingerprints),
        reference_records,
        threshold,
        ad_metadata,
    )


def assess_reference_coverage(
    molecule: Chem.Mol,
    reference_fingerprints: tuple,
    reference_records: pd.DataFrame,
) -> tuple[float, dict]:
    """Exact same maximum-Tanimoto calculation used in the Streamlit app."""
    query_fp = FINGERPRINT_GENERATOR.GetFingerprint(molecule)
    similarities = np.asarray(
        DataStructs.BulkTanimotoSimilarity(query_fp, list(reference_fingerprints)),
        dtype=float,
    )
    if similarities.size != EXPECTED_REFERENCE_COUNT or not np.isfinite(similarities).all():
        fail("Training-reference similarity calculation returned invalid results.")
    nearest_position = int(np.argmax(similarities))
    return float(similarities[nearest_position]), reference_records.iloc[nearest_position].to_dict()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, p1: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return {
        "n": int(len(y_true)),
        "positive_prevalence": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p1)),
        "average_precision": float(average_precision_score(y_true, p1)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def stratified_bootstrap_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p1: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Percentile CIs from class-stratified compound-level bootstrap resampling."""
    rng = np.random.default_rng(seed)
    neg_idx = np.flatnonzero(y_true == 0)
    pos_idx = np.flatnonzero(y_true == 1)
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        fail("Both classes are required for stratified bootstrap intervals.")

    metric_names = [
        "accuracy", "balanced_accuracy", "precision", "recall_sensitivity",
        "specificity", "f1", "roc_auc", "average_precision", "mcc",
    ]
    samples: dict[str, list[float]] = {name: [] for name in metric_names}

    for _ in range(n_bootstrap):
        draw_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        draw_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        indices = np.concatenate([draw_neg, draw_pos])
        rng.shuffle(indices)
        metrics = calculate_metrics(y_true[indices], y_pred[indices], p1[indices])
        for name in metric_names:
            value = metrics[name]
            if np.isfinite(value):
                samples[name].append(float(value))

    intervals: dict[str, tuple[float, float]] = {}
    for name, values in samples.items():
        if len(values) < int(0.95 * n_bootstrap):
            intervals[name] = (float("nan"), float("nan"))
        else:
            low, high = np.quantile(values, [0.025, 0.975])
            intervals[name] = (float(low), float(high))
    return intervals


def evaluate_subgroup(
    frame: pd.DataFrame,
    label_col: str = "external_label",
) -> dict[str, Any]:
    """Descriptive subgroup metrics; ROC-AUC/AP omitted if subgroup lacks a class."""
    y = frame[label_col].astype(int).to_numpy()
    pred = frame["predicted_label"].astype(int).to_numpy()
    p1 = frame["probability_y1"].astype(float).to_numpy()
    result: dict[str, Any] = {
        "n": len(frame),
        "y0_count": int((y == 0).sum()),
        "y1_count": int((y == 1).sum()),
    }
    if len(np.unique(y)) == 2:
        result.update(calculate_metrics(y, pred, p1))
    else:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        result.update({
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float("nan"),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall_sensitivity": float(recall_score(y, pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
            "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) == 2 else float("nan"),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    return result


def write_plots(y_true: np.ndarray, y_pred: np.ndarray, p1: np.ndarray) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, p1)
    auc = roc_auc_score(y_true, p1)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot(fpr, tpr, label=f"External ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="External CYP3A4 validation: ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "external_roc_curve.png", dpi=300)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_true, p1)
    ap = average_precision_score(y_true, p1)
    prevalence = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot(recall, precision, label=f"Average precision = {ap:.3f}")
    ax.axhline(prevalence, linestyle="--", linewidth=1, label=f"Prevalence = {prevalence:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="External CYP3A4 validation: precision-recall curve")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "external_precision_recall_curve.png", dpi=300)
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    image = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Non-inhibitor", "Inhibitor"],
        yticklabels=["Non-inhibitor", "Inhibitor"],
        ylabel="True label", xlabel="Predicted label",
        title="External validation: confusion matrix",
    )
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "external_confusion_matrix.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.hist(p1[y_true == 0], bins=np.linspace(0, 1, 21), alpha=0.65, label="True Y=0")
    ax.hist(p1[y_true == 1], bins=np.linspace(0, 1, 21), alpha=0.65, label="True Y=1")
    ax.axvline(0.5, linestyle="--", linewidth=1, label="Model decision boundary (0.5)")
    ax.set(xlabel="Model-estimated P(Y=1)", ylabel="Compound count", title="External prediction score distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "external_probability_distribution.png", dpi=300)
    plt.close(fig)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading locked external cohort and original scaffold-trained assets...")
    (
        cohort,
        model,
        feature_names,
        reference_fingerprints,
        reference_records,
        ad_threshold,
        ad_metadata,
    ) = load_inputs_and_model()

    print(f"External compounds: {len(cohort)}")
    print(f"Class distribution: Y=0 {(cohort['external_label'] == 0).sum()}, Y=1 {(cohort['external_label'] == 1).sum()}")
    print(f"Scaffold training references: {len(reference_fingerprints)}")
    print(f"Applicability-domain threshold: {ad_threshold:.6f}")
    print("Running inference only; model parameters and decision rule are unchanged...")

    output_rows: list[dict[str, Any]] = []
    for row_number, (_, row) in enumerate(cohort.iterrows(), start=1):
        smiles = str(row["PUBCHEM_EXT_DATASOURCE_SMILES"]).strip()
        try:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                fail(f"RDKit could not parse SMILES at external row {row_number}.")
            prediction = predict_compound(smiles, model, feature_names)
            similarity, nearest = assess_reference_coverage(
                prediction["molecule"], reference_fingerprints, reference_records
            )

            label = int(prediction["predicted_label"])
            p1 = float(prediction["probability_y1"])
            if not np.isfinite(p1) or not 0.0 <= p1 <= 1.0:
                fail(f"Invalid model probability at external row {row_number}: {p1}")

            result = row.to_dict()
            result.update({
                "model_status": "Success",
                "canonical_smiles_model": prediction["canonical_smiles"],
                "predicted_label": label,
                "predicted_class": "Inhibitor (Y=1)" if label == 1 else "Non-inhibitor (Y=0)",
                "probability_y1": p1,
                "probability_y0": 1.0 - p1,
                "max_training_tanimoto": similarity,
                "reference_coverage": "Within reference coverage" if similarity >= ad_threshold else "Below reference coverage",
                "nearest_training_source_index": int(nearest["source_index"]),
                "nearest_training_assay_label": int(nearest["Y"]),
                "nearest_training_smiles": str(nearest["SMILES"]),
            })
            for name, value in prediction["descriptors"].items():
                result[f"descriptor_{name}"] = float(value)
            output_rows.append(result)
        except Exception as exc:
            error_row = row.to_dict()
            error_row.update({
                "model_status": "Error",
                "model_error": f"{type(exc).__name__}: {exc}",
            })
            output_rows.append(error_row)

        if row_number % 25 == 0 or row_number == len(cohort):
            print(f"Processed {row_number}/{len(cohort)}")

    predictions = pd.DataFrame(output_rows)
    prediction_path = OUTPUT_DIR / "external_validation_predictions.csv"
    predictions.to_csv(prediction_path, index=False)

    failures = predictions.loc[predictions["model_status"] != "Success"]
    if not failures.empty:
        failures.to_csv(OUTPUT_DIR / "external_validation_inference_errors.csv", index=False)
        fail(
            f"{len(failures)} compounds failed inference. Predictions were saved, "
            "but no cohort performance metrics were calculated. Review the error file."
        )

    if len(predictions) != EXPECTED_COHORT_SIZE:
        fail(f"Expected {EXPECTED_COHORT_SIZE} predictions, found {len(predictions)}.")

    y_true = predictions["external_label"].astype(int).to_numpy()
    y_pred = predictions["predicted_label"].astype(int).to_numpy()
    p1 = predictions["probability_y1"].astype(float).to_numpy()

    metrics = calculate_metrics(y_true, y_pred, p1)
    intervals = stratified_bootstrap_intervals(y_true, y_pred, p1)

    metric_rows = []
    for name, value in metrics.items():
        if name in intervals:
            low, high = intervals[name]
        else:
            low, high = float("nan"), float("nan")
        metric_rows.append({
            "metric": name,
            "value": value,
            "bootstrap_95ci_low": low,
            "bootstrap_95ci_high": high,
        })
    pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "external_validation_metrics.csv", index=False)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    confusion_frame = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Y=0", "Actual Y=1"],
        columns=["Predicted Y=0", "Predicted Y=1"],
    )
    confusion_frame.to_csv(OUTPUT_DIR / "external_confusion_matrix.csv")

    predictions["applicability_domain_group"] = predictions["reference_coverage"]
    subgroup_rows = []
    for group, subset in predictions.groupby("applicability_domain_group", dropna=False):
        row = evaluate_subgroup(subset)
        row["applicability_domain_group"] = group
        subgroup_rows.append(row)
    pd.DataFrame(subgroup_rows).to_csv(OUTPUT_DIR / "external_performance_by_applicability_domain.csv", index=False)

    # Secondary sensitivity analysis restricted to definitive PubChem outcomes.
    # This does not replace the primary paper-defined label analysis.
    outcome_clean = predictions["PUBCHEM_ACTIVITY_OUTCOME"].fillna("").astype(str).str.strip().str.casefold()
    strict_mask = outcome_clean.isin({"active", "inactive"})
    strict_subset = predictions.loc[strict_mask].copy()
    strict_metrics: dict[str, float] | None = None
    strict_intervals: dict[str, tuple[float, float]] | None = None
    strict_label_consistency = True
    if not strict_subset.empty:
        expected_from_outcome = outcome_clean.loc[strict_mask].map({"active": 1, "inactive": 0}).astype(int).to_numpy()
        strict_y = strict_subset["external_label"].astype(int).to_numpy()
        strict_label_consistency = bool(np.array_equal(strict_y, expected_from_outcome))
        if len(np.unique(strict_y)) == 2:
            strict_pred = strict_subset["predicted_label"].astype(int).to_numpy()
            strict_p1 = strict_subset["probability_y1"].astype(float).to_numpy()
            strict_metrics = calculate_metrics(strict_y, strict_pred, strict_p1)
            strict_intervals = stratified_bootstrap_intervals(
                strict_y, strict_pred, strict_p1,
                n_bootstrap=BOOTSTRAP_REPLICATES,
                seed=BOOTSTRAP_SEED + 1,
            )
            strict_rows = []
            for name, value in strict_metrics.items():
                low, high = strict_intervals.get(name, (float("nan"), float("nan")))
                strict_rows.append({
                    "metric": name,
                    "value": value,
                    "bootstrap_95ci_low": low,
                    "bootstrap_95ci_high": high,
                })
            pd.DataFrame(strict_rows).to_csv(
                OUTPUT_DIR / "external_pubchem_definitive_outcome_sensitivity_metrics.csv",
                index=False,
            )
        strict_subset.to_csv(
            OUTPUT_DIR / "external_pubchem_definitive_outcome_sensitivity_predictions.csv",
            index=False,
        )

    # Descriptive breakdown of the threshold-negative inhibitor-phenotype group.
    phenotype_clean = predictions["Phenotype"].fillna("").astype(str).str.strip().str.casefold()
    rationale_groups = {
        "Source phenotype Inactive": phenotype_clean.eq("inactive"),
        "Inhibitor phenotype meeting paper activity threshold": phenotype_clean.eq("inhibitor") & predictions["external_label"].eq(1),
        "Inhibitor phenotype below paper activity threshold": phenotype_clean.eq("inhibitor") & predictions["external_label"].eq(0),
    }
    rationale_rows = []
    for group_name, mask in rationale_groups.items():
        subset = predictions.loc[mask]
        if subset.empty:
            continue
        rationale_rows.append({
            "group": group_name,
            "n": len(subset),
            "external_y0": int((subset["external_label"] == 0).sum()),
            "external_y1": int((subset["external_label"] == 1).sum()),
            "predicted_y1": int((subset["predicted_label"] == 1).sum()),
            "predicted_y1_rate": float((subset["predicted_label"] == 1).mean()),
            "mean_model_probability_y1": float(subset["probability_y1"].mean()),
            "within_reference_coverage": int((subset["reference_coverage"] == "Within reference coverage").sum()),
            "below_reference_coverage": int((subset["reference_coverage"] == "Below reference coverage").sum()),
        })
    pd.DataFrame(rationale_rows).to_csv(
        OUTPUT_DIR / "external_source_phenotype_subgroups.csv", index=False
    )

    source_outcomes = predictions["PUBCHEM_ACTIVITY_OUTCOME"].fillna("Missing").value_counts().to_dict()
    source_phenotypes = predictions["Phenotype"].fillna("Missing").value_counts().to_dict()
    coverage_counts = predictions["reference_coverage"].value_counts().to_dict()

    report_lines = [
        "PubChem AID 1919971 external evaluation of the locked CYP3A4 model",
        "===================================================================",
        "",
        "MODEL AND EVALUATION POLICY",
        "- Saved scaffold-tuned XGBoost model loaded via src.predict_compound.load_model().",
        "- No model retraining, hyperparameter tuning, threshold selection, or calibration was performed.",
        "- Single-compound inference reused src.predict_compound.predict_compound().",
        "- Binary class labels are the curated NCATS paper activity-profile labels.",
        "- Predicted class is the saved model's predict() output; probabilities are model-estimated outputs.",
        "- Applicability-domain similarity uses radius-2, 2048-bit Morgan fingerprints, chirality and bond types enabled.",
        "- Reference set is the 8,555 compounds in the original scaffold-training partition.",
        f"- Operational applicability-domain threshold: {ad_threshold:.6f}.",
        "- External probabilities have not been assessed for calibration.",
        "",
        "COHORT",
        f"- Total compounds: {len(predictions)}",
        f"- Inhibitors (Y=1): {int((y_true == 1).sum())}",
        f"- Non-inhibitors (Y=0): {int((y_true == 0).sum())}",
        f"- Positive prevalence: {float(np.mean(y_true)):.6f} ({100*np.mean(y_true):.2f}%)",
        f"- Original PubChem outcomes: {source_outcomes}",
        f"- Original phenotypes: {source_phenotypes}",
        "",
        "EXTERNAL PERFORMANCE",
    ]
    for name, value in metrics.items():
        if name in intervals:
            low, high = intervals[name]
            report_lines.append(f"- {name}: {value:.6f} (stratified compound-bootstrap 95% CI {low:.6f} to {high:.6f})")
        else:
            report_lines.append(f"- {name}: {value}")
    report_lines += [
        "",
        "CONFUSION MATRIX",
        f"- TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        "",
        "APPLICABILITY-DOMAIN COVERAGE",
        f"- Coverage groups: {coverage_counts}",
        "- Coverage is a structural reference-coverage indicator, not a probability of correctness.",
        "",
        "INTERPRETATION LIMITATIONS",
        "- This is cross-assay evaluation: the external NCATS/PubChem assay differs from the Veith benchmark.",
        "- The external cohort is small and class-imbalanced; uncertainty intervals should be considered.",
        "- Stratified bootstrap resamples compounds within class and does not capture all assay/source selection uncertainty.",
        "- The external cohort is provisionally chemically independent based on the combined RDKit and Standard InChI screens; exhaustive chemical equivalence cannot be guaranteed.",
        "- 19 retained records have an Inhibitor phenotype but do not meet the paper's binary curve/efficacy threshold; they remain flagged in the input cohort.",
        "- Three activators were excluded from the primary binary cohort and were not included in these metrics.",
        "- Model-estimated probabilities are not established as calibrated probabilities.",
        "- Results do not constitute experimental confirmation or clinical drug-drug interaction risk prediction.",
        "",
        "SECONDARY PUBCHEM OUTCOME SENSITIVITY ANALYSIS",
        f"- Definitive PubChem Active/Inactive outcome subset size: {int(strict_mask.sum())}",
        f"- Curated external labels agree with Active=1 / Inactive=0 in this subset: {strict_label_consistency}",
        "- This subset analysis is secondary and does not replace the primary NCATS paper-rule evaluation.",
        "- See external_pubchem_definitive_outcome_sensitivity_metrics.csv when both classes are present.",
        "",
        "SOURCE-PHENOTYPE SUBGROUPS",
        "- See external_source_phenotype_subgroups.csv for the source Inactive, threshold-positive Inhibitor, and threshold-negative Inhibitor groups.",
        "",
        "OUTPUT FILES",
        "- external_validation_predictions.csv",
        "- external_validation_metrics.csv",
        "- external_confusion_matrix.csv",
        "- external_performance_by_applicability_domain.csv",
        "- external_pubchem_definitive_outcome_sensitivity_predictions.csv",
        "- external_pubchem_definitive_outcome_sensitivity_metrics.csv",
        "- external_source_phenotype_subgroups.csv",
        "- external_roc_curve.png",
        "- external_precision_recall_curve.png",
        "- external_confusion_matrix.png",
        "- external_probability_distribution.png",
    ]
    (OUTPUT_DIR / "external_validation_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    write_plots(y_true, y_pred, p1)

    print("\nExternal validation completed")
    print("====================================")
    print(f"Predictions: {len(predictions)} / {EXPECTED_COHORT_SIZE}")
    print(f"Errors: {len(failures)}")
    print(f"Applicability-domain threshold: {ad_threshold:.6f}")
    print("\nMetrics:")
    for key in ["accuracy", "balanced_accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "mcc"]:
        low, high = intervals[key]
        print(f"  {key:22s} {metrics[key]:.6f}  (95% CI {low:.6f}, {high:.6f})")
    print(f"\nConfusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Applicability-domain groups: {coverage_counts}")
    print(f"\nOutputs: {OUTPUT_DIR.relative_to(ROOT)}")
    print("No model retraining or tuning was performed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)

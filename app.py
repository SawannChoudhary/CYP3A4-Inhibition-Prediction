"""Streamlit interface for the CYP3A4 assay-label prediction project."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

# Ensure imports work when Streamlit is launched from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict_compound import load_model, predict_compound  # noqa: E402

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
SPLIT_FILE = PROJECT_ROOT / "data" / "processed" / "splits" / "scaffold_split.csv"
AD_METADATA_FILE = (
    PROJECT_ROOT / "results" / "applicability_domain" / "applicability_domain_metadata.json"
)

FP_RADIUS = 2
FP_SIZE = 2048
MAX_BATCH_ROWS = 5000
FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_SIZE,
    includeChirality=True,
    useBondTypes=True,
)

st.set_page_config(
    page_title="CYP3A4 Inhibition Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the trained model and training reference set...")
def load_app_assets():
    """Load the model and build the scaffold-training reference fingerprints once."""
    required_files = [RAW_FILE, SPLIT_FILE, AD_METADATA_FILE]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "Required project file(s) not found:\n" + "\n".join(missing_files)
        )

    model, feature_names = load_model()
    raw = pd.read_csv(RAW_FILE)
    split_df = pd.read_csv(SPLIT_FILE)
    with AD_METADATA_FILE.open("r", encoding="utf-8") as handle:
        ad_metadata = json.load(handle)

    required_raw_columns = {"SMILES", "Y"}
    required_split_columns = {"source_index", "split", "Y"}
    if not required_raw_columns.issubset(raw.columns):
        raise ValueError("Raw dataset must contain SMILES and Y columns.")
    if not required_split_columns.issubset(split_df.columns):
        raise ValueError(
            "Scaffold split file must contain source_index, split and Y columns."
        )

    split_df["source_index"] = pd.to_numeric(
        split_df["source_index"], errors="raise"
    ).astype(int)
    split_df["split"] = split_df["split"].astype(str).str.lower()
    split_df["Y"] = pd.to_numeric(split_df["Y"], errors="raise").astype(int)

    if split_df["source_index"].duplicated().any():
        raise ValueError("Duplicate source_index values found in scaffold_split.csv.")

    expected_indices = set(range(len(raw)))
    observed_indices = set(split_df["source_index"].tolist())
    if observed_indices != expected_indices:
        raise ValueError(
            "The scaffold split source_index values do not match the raw dataset rows. "
            "Restore the correct scaffold_split.csv."
        )

    split_labels = (
        split_df.set_index("source_index")["Y"]
        .reindex(range(len(raw)))
        .to_numpy()
    )
    raw_labels = pd.to_numeric(raw["Y"], errors="raise").astype(int).to_numpy()
    if not np.array_equal(raw_labels, split_labels):
        raise ValueError("Raw dataset labels and scaffold split labels are misaligned.")

    reference_indices = sorted(
        split_df.loc[split_df["split"] == "train", "source_index"].tolist()
    )
    expected_reference_count = int(ad_metadata["reference_compounds"])
    if len(reference_indices) != expected_reference_count:
        raise ValueError(
            f"Expected {expected_reference_count} scaffold-training references, "
            f"found {len(reference_indices)}."
        )

    reference_records = raw.iloc[reference_indices][["SMILES", "Y"]].copy()
    reference_records.insert(0, "source_index", reference_indices)
    reference_records = reference_records.reset_index(drop=True)

    reference_fingerprints = []
    for source_index, smiles in zip(
        reference_records["source_index"], reference_records["SMILES"]
    ):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(
                f"Invalid SMILES in training reference at source_index {source_index}."
            )
        reference_fingerprints.append(FINGERPRINT_GENERATOR.GetFingerprint(molecule))

    threshold = float(ad_metadata["operational_similarity_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Applicability-domain threshold must be between 0 and 1.")

    return (
        model,
        feature_names,
        tuple(reference_fingerprints),
        reference_records,
        threshold,
        ad_metadata,
    )


def assess_reference_coverage(molecule, reference_fingerprints, reference_records):
    """Return maximum training-set Tanimoto similarity and nearest reference."""
    query_fingerprint = FINGERPRINT_GENERATOR.GetFingerprint(molecule)
    similarities = np.asarray(
        DataStructs.BulkTanimotoSimilarity(
            query_fingerprint, list(reference_fingerprints)
        ),
        dtype=float,
    )
    if similarities.size == 0 or not np.isfinite(similarities).all():
        raise RuntimeError("Could not calculate a valid training-reference similarity.")

    nearest_position = int(np.argmax(similarities))
    nearest_record = reference_records.iloc[nearest_position].to_dict()
    return float(similarities[nearest_position]), nearest_record


def render_prediction(result, similarity, nearest_record, threshold):
    """Render model output, structural coverage and compound descriptors."""
    st.divider()
    st.subheader("Prediction result")

    prediction_col, probability_col, coverage_col = st.columns(3)
    with prediction_col:
        st.metric(
            "Predicted assay class",
            "Inhibitor (Y=1)" if result["predicted_label"] == 1 else "Non-inhibitor (Y=0)",
        )
    with probability_col:
        st.metric("Model-estimated P(Y=1)", f"{result['probability_y1']:.1%}")
    with coverage_col:
        st.metric("Maximum training Tanimoto", f"{similarity:.3f}")

    st.progress(
        min(max(float(result["probability_y1"]), 0.0), 1.0),
        text="Model-estimated probability of the inhibitor class (Y=1)",
    )

    if similarity >= threshold:
        st.success(
            f"Within reference coverage: similarity {similarity:.3f} is at or above "
            f"the operational threshold ({threshold:.3f})."
        )
    else:
        st.warning(
            f"Below reference coverage: similarity {similarity:.3f} is below "
            f"the operational threshold ({threshold:.3f}). Interpret this prediction "
            "with additional structural caution."
        )

    structure_col, detail_col = st.columns([1, 1.35], gap="large")
    with structure_col:
        st.markdown("#### Submitted molecular structure")
        structure_image = Draw.MolToImage(result["molecule"], size=(420, 320))
        st.image(structure_image, width="stretch")
        st.caption("Canonical isomeric SMILES")
        st.code(result["canonical_smiles"], language="text")

    with detail_col:
        st.markdown("#### Physicochemical descriptors")
        descriptor_labels = {
            "molecular_weight": "Molecular weight (Da)",
            "logP": "LogP",
            "TPSA": "TPSA (Å²)",
            "HBD": "H-bond donors",
            "HBA": "H-bond acceptors",
            "rotatable_bonds": "Rotatable bonds",
            "aromatic_rings": "Aromatic rings",
        }
        descriptor_table = pd.DataFrame(
            [
                {
                    "Descriptor": descriptor_labels.get(name, name),
                    "Value": round(float(value), 4),
                }
                for name, value in result["descriptors"].items()
            ]
        )
        st.dataframe(descriptor_table, hide_index=True, width="stretch")
        active_bits = int(
            result["input_features"].filter(regex=r"^morgan_").to_numpy().sum()
        )
        st.caption(
            f"Morgan fingerprint: {active_bits} active bits out of {FP_SIZE} "
            f"(radius {FP_RADIUS}, chirality enabled)."
        )

    with st.expander("Nearest compound in the training reference set"):
        st.write(f"**Training source index:** {int(nearest_record['source_index'])}")
        st.write(
            f"**Reference assay label:** {int(nearest_record['Y'])} "
            f"({'inhibitor' if int(nearest_record['Y']) == 1 else 'non-inhibitor'})"
        )
        st.write(f"**Tanimoto similarity:** {similarity:.4f}")
        st.code(str(nearest_record["SMILES"]), language="text")

    st.caption(
        "Interpretation: the classifier estimates the CYP3A4 assay label represented "
        "in the project dataset. The probability is a model output, not a calibrated "
        "clinical risk estimate. Tanimoto similarity measures structural overlap with "
        "the training reference set, not biochemical similarity or probability of "
        "being correct. Neither output is experimental confirmation or a clinical "
        "drug-drug interaction assessment."
    )


def _batch_error_row(original_row: dict[str, Any], input_row: int, message: str) -> dict[str, Any]:
    """Preserve source columns and append an explicit invalid/error status."""
    output = dict(original_row)
    output.update(
        {
            "input_row": input_row,
            "model_status": "Error",
            "model_error": message,
            "canonical_smiles": None,
            "predicted_class": None,
            "predicted_label": None,
            "probability_y1": np.nan,
            "probability_y0": np.nan,
            "max_training_tanimoto": np.nan,
            "reference_coverage": None,
            "nearest_training_source_index": np.nan,
            "nearest_training_assay_label": np.nan,
            "nearest_training_smiles": None,
        }
    )
    return output


def run_batch_predictions(
    batch_df: pd.DataFrame,
    smiles_column: str,
    model,
    feature_names,
    reference_fingerprints,
    reference_records,
    threshold: float,
    progress_bar,
    status_area,
) -> pd.DataFrame:
    """Run one-compound inference for every input row; retain invalid rows as errors."""
    result_rows: list[dict[str, Any]] = []
    total = len(batch_df)

    for zero_based_index, (_, source_row) in enumerate(batch_df.iterrows()):
        input_row = zero_based_index + 1
        row_dict = source_row.to_dict()
        raw_smiles = source_row[smiles_column]

        if pd.isna(raw_smiles) or not str(raw_smiles).strip():
            result_rows.append(
                _batch_error_row(row_dict, input_row, "SMILES value is empty.")
            )
        else:
            smiles = str(raw_smiles).strip()
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                result_rows.append(
                    _batch_error_row(row_dict, input_row, "Invalid SMILES: RDKit could not parse this value.")
                )
            else:
                try:
                    prediction = predict_compound(smiles, model, feature_names)
                    similarity, nearest_record = assess_reference_coverage(
                        prediction["molecule"],
                        reference_fingerprints,
                        reference_records,
                    )
                    y1_probability = float(prediction["probability_y1"])
                    predicted_label = int(prediction["predicted_label"])
                    output = dict(row_dict)
                    output.update(
                        {
                            "input_row": input_row,
                            "model_status": "Success",
                            "model_error": None,
                            "canonical_smiles": prediction["canonical_smiles"],
                            "predicted_class": (
                                "Inhibitor (Y=1)"
                                if predicted_label == 1
                                else "Non-inhibitor (Y=0)"
                            ),
                            "predicted_label": predicted_label,
                            "probability_y1": y1_probability,
                            "probability_y0": 1.0 - y1_probability,
                            "max_training_tanimoto": similarity,
                            "reference_coverage": (
                                "Within reference coverage"
                                if similarity >= threshold
                                else "Below reference coverage"
                            ),
                            "nearest_training_source_index": int(nearest_record["source_index"]),
                            "nearest_training_assay_label": int(nearest_record["Y"]),
                            "nearest_training_smiles": str(nearest_record["SMILES"]),
                        }
                    )
                    for descriptor_name, descriptor_value in prediction["descriptors"].items():
                        output[f"descriptor_{descriptor_name}"] = float(descriptor_value)
                    result_rows.append(output)
                except Exception as error:
                    result_rows.append(
                        _batch_error_row(
                            row_dict,
                            input_row,
                            f"Prediction failed: {type(error).__name__}: {error}",
                        )
                    )

        completed = zero_based_index + 1
        if completed == total or completed % 5 == 0:
            progress_bar.progress(completed / total)
            status_area.write(f"Processed {completed:,} of {total:,} input rows")

    return pd.DataFrame(result_rows)


# -----------------------------------------------------------------------------
# Page layout

st.title("CYP3A4 Inhibition Predictor")
st.markdown(
    "Predict the **assay-labelled CYP3A4 inhibition class** of a small molecule "
    "from its SMILES representation."
)
st.caption(
    "Scaffold-trained XGBoost model | 2,055 molecular features | "
    "2,048-bit Morgan fingerprints + 7 physicochemical descriptors"
)

with st.sidebar:
    st.header("Model information")
    st.write("**Classifier:** XGBoost, scaffold-tuned")
    st.write("**Validation strategy:** Bemis-Murcko scaffold split")
    st.write("**Training reference set:** 8,555 compounds")
    st.write("**Positive class:** Y=1, inhibitor")
    st.write("**Negative class:** Y=0, non-inhibitor")
    st.divider()
    st.caption(
        "SMILES are processed by the Streamlit server running this app. When you "
        "launch it locally, processing occurs on your computer; this code does not "
        "call an external prediction API."
    )

try:
    (
        model,
        feature_names,
        reference_fingerprints,
        reference_records,
        ad_threshold,
        ad_metadata,
    ) = load_app_assets()
except Exception as error:
    st.error("The prediction assets could not be loaded.")
    st.exception(error)
    st.stop()

single_tab, batch_tab = st.tabs(["Single molecule", "Batch prediction"])

with single_tab:
    with st.form("compound_prediction_form"):
        smiles_input = st.text_area(
            "Molecular SMILES",
            height=110,
            placeholder="Paste a valid SMILES string here...",
            help="Enter one molecule as a SMILES string. The app validates it with RDKit.",
        )
        submitted = st.form_submit_button(
            "Predict CYP3A4 inhibition",
            type="primary",
            width="stretch",
        )

    if submitted:
        st.session_state.pop("last_prediction", None)
        if not smiles_input.strip():
            st.error("Enter a SMILES string before running the prediction.")
        else:
            try:
                with st.spinner("Generating molecular features and running prediction..."):
                    prediction_result = predict_compound(
                        smiles_input,
                        model,
                        feature_names,
                    )
                    max_similarity, nearest_reference = assess_reference_coverage(
                        prediction_result["molecule"],
                        reference_fingerprints,
                        reference_records,
                    )
                    st.session_state["last_prediction"] = (
                        prediction_result,
                        max_similarity,
                        nearest_reference,
                    )
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

    if "last_prediction" in st.session_state:
        prediction_result, max_similarity, nearest_reference = st.session_state[
            "last_prediction"
        ]
        render_prediction(
            prediction_result,
            max_similarity,
            nearest_reference,
            ad_threshold,
        )

    with st.expander("How the applicability-domain indicator is calculated"):
        st.write(
            "The submitted molecule is compared with the 8,555 compounds assigned to "
            "the scaffold-training partition. Similarity is the maximum Morgan "
            "fingerprint Tanimoto coefficient against that reference set. The displayed "
            "threshold is the 5th percentile of leave-one-out nearest-neighbour "
            "similarities calculated within the training partition."
        )
        st.write(
            f"**Operational threshold:** {ad_threshold:.6f} "
            f"({100 * float(ad_metadata['threshold_quantile']):.0f}th percentile)"
        )
        st.warning(
            "This is a structural reference-coverage rule. It is not a calibrated "
            "probability of prediction accuracy and does not establish biochemical "
            "similarity."
        )

with batch_tab:
    st.subheader("Batch prediction")
    st.write(
        "Upload a CSV containing a column named **SMILES**. The app will predict "
        "each valid molecule, calculate its maximum Tanimoto similarity to the "
        "scaffold-training reference set, and retain invalid rows with an error message."
    )

    template_csv = "SMILES\nCCO\nCC(=O)Oc1ccccc1C(=O)O\n"
    st.download_button(
        "Download CSV template",
        data=template_csv,
        file_name="cyp3a4_batch_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload compound CSV",
        type=["csv"],
        help="The file must contain one column named SMILES. Other columns are retained in the output.",
        key="batch_csv_uploader",
    )

    batch_df = None
    batch_digest = None
    smiles_column = None
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        batch_digest = hashlib.sha256(file_bytes).hexdigest()
        if st.session_state.get("batch_digest") != batch_digest:
            st.session_state.pop("batch_results", None)
            st.session_state.pop("batch_result_digest", None)
        st.session_state["batch_digest"] = batch_digest
        try:
            batch_df = pd.read_csv(io.BytesIO(file_bytes))
            smiles_column = next(
                (
                    column
                    for column in batch_df.columns
                    if str(column).strip().casefold() == "smiles"
                ),
                None,
            )
            if smiles_column is None:
                st.error("No SMILES column found. Rename the input column to 'SMILES'.")
                batch_df = None
            elif batch_df.empty:
                st.error("The uploaded CSV contains no data rows.")
                batch_df = None
            elif len(batch_df) > MAX_BATCH_ROWS:
                st.error(
                    f"This file contains {len(batch_df):,} rows. The current batch limit "
                    f"is {MAX_BATCH_ROWS:,} rows. Split the file into smaller CSV files."
                )
                batch_df = None
            else:
                st.caption(
                    f"Loaded {len(batch_df):,} rows and {len(batch_df.columns):,} columns. "
                    f"SMILES column detected: '{smiles_column}'."
                )
                st.dataframe(batch_df.head(8), hide_index=True, width="stretch")
        except Exception as error:
            st.error(f"Could not read the uploaded CSV: {error}")
            batch_df = None

    if uploaded_file is None:
        st.session_state.pop("batch_digest", None)
        st.session_state.pop("batch_result_digest", None)
        st.session_state.pop("batch_results", None)

    if batch_df is not None and batch_digest:
        run_batch = st.button(
            f"Run batch prediction for {len(batch_df):,} rows",
            type="primary",
            width="stretch",
            key="run_batch_prediction",
        )
        if run_batch:
            progress_bar = st.progress(0.0)
            status_area = st.empty()
            try:
                with st.spinner("Running predictions. Please keep this browser tab open..."):
                    batch_results = run_batch_predictions(
                        batch_df=batch_df,
                        smiles_column=smiles_column,
                        model=model,
                        feature_names=feature_names,
                        reference_fingerprints=reference_fingerprints,
                        reference_records=reference_records,
                        threshold=ad_threshold,
                        progress_bar=progress_bar,
                        status_area=status_area,
                    )
                st.session_state["batch_results"] = batch_results
                st.session_state["batch_result_digest"] = batch_digest
                st.success("Batch prediction completed.")
            except Exception as error:
                st.error(f"Batch prediction could not be completed: {error}")

    if (
        "batch_results" in st.session_state
        and st.session_state.get("batch_result_digest") == st.session_state.get("batch_digest")
    ):
        batch_results = st.session_state["batch_results"]
        successful = int((batch_results["model_status"] == "Success").sum())
        failed = int((batch_results["model_status"] != "Success").sum())
        inhibitors = int((batch_results["predicted_label"] == 1).sum())
        non_inhibitors = int((batch_results["predicted_label"] == 0).sum())

        st.divider()
        st.markdown("#### Batch summary")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Total input rows", f"{len(batch_results):,}")
        metric_cols[1].metric("Successful predictions", f"{successful:,}")
        metric_cols[2].metric("Inhibitor predictions", f"{inhibitors:,}")
        metric_cols[3].metric("Errors / invalid rows", f"{failed:,}")
        st.caption(
            f"Non-inhibitor predictions: {non_inhibitors:,}. These are model predictions, "
            "not experimentally confirmed labels."
        )

        successful_results = batch_results.loc[
            batch_results["model_status"] == "Success"
        ]
        if not successful_results.empty:
            coverage_counts = successful_results["reference_coverage"].value_counts()
            within_count = int(coverage_counts.get("Within reference coverage", 0))
            below_count = int(coverage_counts.get("Below reference coverage", 0))
            coverage_cols = st.columns(2)
            coverage_cols[0].metric("Within reference coverage", f"{within_count:,}")
            coverage_cols[1].metric("Below reference coverage", f"{below_count:,}")

        st.markdown("#### Prediction results")
        st.dataframe(batch_results, hide_index=True, width="stretch", height=420)

        csv_output = batch_results.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download batch prediction results (CSV)",
            data=csv_output,
            file_name="cyp3a4_batch_predictions.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
            key="download_batch_predictions",
        )

        st.caption(
            "The probability columns are model-estimated outputs and have not been "
            "established as calibrated probabilities. Applicability-domain status is "
            "based on structural similarity to the scaffold-training reference set; "
            "it is not a probability that a prediction is correct."
        )

st.divider()
st.caption(
    "Research prototype for computational prioritisation. Not intended for "
    "clinical decision-making or replacement of experimental CYP3A4 assays."
)

# Machine Learning-Based Prediction of CYP3A4 Inhibition

**Scaffold-aware cheminformatics and machine-learning workflow for predicting assay-labelled CYP3A4 inhibition from molecular structure.**

[GitHub repository](https://github.com/SawannChoudhary/CYP3A4-Inhibition-Prediction) · [Therapeutics Data Commons dataset](https://tdcommons.ai/single_pred_tasks/adme/#cyp-p450-3a4-inhibition-veith-et-al)

## Project overview

Cytochrome P450 3A4 (CYP3A4) is an important drug-metabolising enzyme. Inhibition of CYP3A4 can affect the metabolism of co-administered compounds. This project develops and evaluates machine-learning classifiers that predict the **benchmark dataset's assay-labelled CYP3A4 inhibition class** from small-molecule structures.

The workflow covers molecular data auditing, RDKit-based feature generation, random and Bemis-Murcko scaffold splitting, model selection, independent scaffold-test evaluation, SHAP-based interpretation, applicability-domain assessment, and a Streamlit prediction application.

> **Scope:** The model predicts the binary label supplied by the CYP3A4_Veith benchmark. It does not predict clinical drug-drug interaction risk, replace CYP3A4 inhibition assays, or establish experimental activity for an individual compound.

## Key results

The benchmark contains **12,328 compounds**. The final scaffold-based test partition contains **1,941 compounds across 964 distinct scaffolds** and was held out from model fitting, hyperparameter selection, and model selection.

The scaffold-tuned XGBoost model achieved the following performance on that independent test partition:

| Metric | Scaffold-test result |
|---|---:|
| ROC-AUC | **0.9107** |
| Average precision | **0.8729** |
| Accuracy | **83.57%** |
| Balanced accuracy | **81.76%** |
| Precision | **82.96%** |
| Recall | **73.30%** |
| F1-score | **0.7783** |
| Matthews correlation coefficient | **0.6517** |

Confusion matrix at the model's 0.5 classification threshold:

| Actual class | Predicted non-inhibitor (0) | Predicted inhibitor (1) |
|---|---:|---:|
| Non-inhibitor (0) | 1,062 | 115 |
| Inhibitor (1) | 204 | 560 |

XGBoost was selected before final test evaluation using the scaffold validation partition. Its validation ROC-AUC was **0.8833**, compared with **0.8803** for Random Forest. The validation difference was modest; the held-out test set was not used to select the model.

## External Validation

The scaffold-trained XGBoost model was evaluated on a separately sourced
NCATS CYP3A4 qHTS dataset from PubChem BioAssay AID 1919971.

The curated primary external cohort contained **177 compounds**:
45 inhibitors and 132 non-inhibitors. Structural overlap screening was
performed before evaluation. Chemical independence remains provisional.

| Metric | External result |
|---|---:|
| Accuracy | 76.27% |
| Balanced accuracy | 53.33% |
| ROC-AUC | 0.7839 |
| Average precision | 0.6124 |
| Recall | 6.67% |
| Specificity | 100.00% |
| F1-score | 0.1250 |

The original classification threshold of 0.5 was retained without
optimisation on the external cohort. The model identified 3 of the
45 labelled inhibitors. This indicates limited sensitivity at the
selected threshold despite some ranking discrimination.

This is a cross-assay evaluation. Differences in assay conditions,
chemical space, and label definitions limit direct comparability
with the Veith benchmark.

The model predicts benchmark assay labels, not clinical drug-drug
interaction risk. No experimental validation or probability
calibration was performed.

**Detailed methodology, cohort curation, results, and limitations:**
[External Validation Report](docs/external_validation.md)

**External assay source:** [PubChem BioAssay AID 1919971](https://pubchem.ncbi.nlm.nih.gov/bioassay/1919971)

## Dataset

- **Dataset:** `CYP3A4_Veith`
- **Source:** Therapeutics Data Commons (TDC), ADME single-prediction tasks
- **Reference dataset size:** 12,328 compounds
- **Input:** SMILES molecular strings
- **Target:** Binary assay label, `Y`
  - `Y = 1`: inhibitor
  - `Y = 0`: non-inhibitor
- **Class counts in the project dataset:** 5,110 inhibitors and 7,218 non-inhibitors

The source dataset is distributed by TDC under **CC BY 4.0**. See the TDC dataset page and the original Veith et al. publication in [References](#references).

The project expects a CSV named `CYP3A4_Veith.csv` with columns `SMILES` and `Y`. The raw dataset is not stored in this Git repository. Obtain it from TDC and ensure that it has the expected column names and row ordering before running the workflow. The project uses `source_index` to preserve row-level traceability across features, split assignments, and predictions.

## Molecular representation

Each compound is represented by **2,055 features**:

### Morgan fingerprints

- 2,048-bit Morgan fingerprint
- Radius: 2
- Chirality: enabled
- Generated with RDKit's Morgan fingerprint generator

### Physicochemical descriptors

1. Molecular weight
2. Calculated LogP
3. Topological polar surface area (TPSA)
4. Hydrogen-bond donors (HBD)
5. Hydrogen-bond acceptors (HBA)
6. Rotatable bonds
7. Aromatic rings

The descriptor calculations use RDKit. Fingerprints are fixed-length hashed representations; a fingerprint bit should not be treated as a unique chemical substructure because different environments can map to the same bit.

## Modelling and validation strategy

Three classifiers were compared in the scaffold-based modelling workflow:

- Logistic Regression
- Random Forest
- XGBoost

A dummy classifier was used as a baseline in the broader model-development workflow. Model selection used scaffold-training data and five-fold `StratifiedGroupKFold` cross-validation with scaffold IDs as groups. The scaffold validation partition was used for model comparison. The final scaffold test partition was reserved for independent evaluation.

### Data partitions

| Split strategy | Partition | Compounds |
|---|---|---:|
| Random stratified | Training | 8,629 |
| Random stratified | Validation | 1,849 |
| Random stratified | Test | 1,850 |
| Bemis-Murcko scaffold | Training | 8,555 |
| Bemis-Murcko scaffold | Validation | 1,832 |
| Bemis-Murcko scaffold | Test | 1,941 |

The scaffold partitions have no overlapping scaffold IDs. Acyclic molecules are assigned individual canonical-SMILES fallback groups rather than being placed into one shared empty-scaffold group.

## Model interpretation

SHAP TreeExplainer was used to examine model behaviour:

- Background set: 100 compounds sampled from scaffold-training data.
- Explanation set: 200 stratified compounds from the scaffold-test partition.
- Explainer: TreeExplainer with interventional feature perturbation.
- Output space: raw model output (log-odds).

The analysis includes global feature importance, descriptor contributions, beeswarm plots, individual false-positive and false-negative explanations, and compound-level contribution summaries. Morgan fingerprint bit environments were also examined. SHAP values describe contributions to the fitted model output; they do not establish causal biochemical mechanisms.

Selected figures:

![SHAP global feature summary](results/shap_analysis/figures/shap_summary_beeswarm_top20.png)

![Global SHAP feature importance](results/shap_analysis/figures/shap_global_importance_top25.png)

![Descriptor SHAP importance](results/shap_analysis/figures/shap_descriptor_importance.png)

## Applicability-domain assessment

Applicability domain (AD) was assessed using maximum Tanimoto similarity between a query compound's radius-2, 2,048-bit Morgan fingerprint and the scaffold-training reference compounds.

- Reference set: 8,555 scaffold-training compounds only.
- Training similarities: leave-one-out nearest-neighbour similarities.
- Operational threshold: **0.306122**, the fifth percentile of the training leave-one-out maximum-similarity distribution.
- Validation and test compounds were compared against the training reference set and were not added to it.

The threshold is a structural reference-coverage rule. It is **not** a calibrated probability, a prediction-confidence score, or proof that a prediction is correct or incorrect. The project reports model-estimated class probability and structural similarity as separate quantities.

## Prediction application

The repository includes a local Streamlit application (`app.py`) with:

- Single-compound prediction from SMILES.
- RDKit molecular structure rendering.
- Model-estimated probabilities for the inhibitor and non-inhibitor classes.
- Display of the seven physicochemical descriptors.
- Applicability-domain status based on maximum training-set Tanimoto similarity.
- Nearest training-reference compound details.
- Batch prediction from CSV files containing a `SMILES` column (maximum 5,000 rows per upload).
- Downloadable batch prediction results.

The batch inference implementation was validated on all 1,941 scaffold-test compounds. All 13 validation checks passed, including exact source-index coverage, predicted-class agreement, probability agreement, independent Tanimoto recomputation, nearest-reference agreement, and AD-status agreement. The maximum absolute probability difference from the saved test predictions was **2.98 × 10⁻⁸**; the maximum Tanimoto difference was **1.11 × 10⁻¹⁶**.

## Repository structure

```text
CYP3A4-Inhibition-Prediction/
├── app.py
├── prepare_scaffold_test_batch.py
├── validate_batch_predictions.py
├── requirements.txt
├── README.md
├── docs/
│   ├── baseline_model_results.md
│   ├── data_splitting.md
│   ├── optimized_model_comparison.md
│   ├── scaffold_evaluation.md
│   ├── test_evaluation.md
│   └── xgboost_optimization_results.md
├── src/
│   ├── data_audit.py
│   ├── feature_extraction.py
│   ├── data_splitting.py
│   ├── model_training.py
│   ├── hyperparameter_tuning.py
│   ├── scaffold_model_selection.py
│   ├── scaffold_test_evaluation.py
│   ├── model_comparison.py
│   ├── test_evaluation.py
│   ├── xgboost_tuning.py
│   ├── predict_compound.py
│   ├── shap_analysis.py
│   ├── compound_level_shap_analysis.py
│   ├── morgan_bit_interpretation.py
│   ├── applicability_domain.py
│   ├── evaluate_applicability_domain.py
│   ├── xgboost_error_analysis.py
│   ├── error_analysis_statistics.py
│   ├── scaffold_bootstrap_analysis.py
│   ├── validate_scaffold_test_inference.py
│   └── verify_morgan_equivalence.py
├── data/                 # Local data; excluded from Git
├── models/               # Local trained models; excluded from Git
└── results/               # Analysis outputs and figures
```

The `src/` directory also contains supporting model-comparison and tuning scripts. Generated raw/processed data and `.joblib` model artifacts are excluded by `.gitignore`; the application therefore requires these files to be supplied locally (see [Local data and model artifacts](#local-data-and-model-artifacts)).

## Installation

The recorded working environment used Python **3.11.18**. The package versions in `requirements.txt` reflect the versions checked in that environment.

### Windows PowerShell

```powershell
git clone https://github.com/SawannChoudhary/CYP3A4-Inhibition-Prediction.git
cd CYP3A4-Inhibition-Prediction

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the activation policy appropriate for your machine or run the environment's Python executable directly. RDKit wheels are included in the pinned requirements; on platforms where the wheel is unavailable, install the matching RDKit release through conda-forge and install the remaining requirements in that environment.

## Local data and model artifacts

Raw data, processed feature matrices/splits, and serialized model files are intentionally excluded from Git. Before running the full analysis or application, place the expected artifacts at the following paths:

| File | Purpose |
|---|---|
| `data/raw/CYP3A4_Veith.csv` | Raw project dataset with `SMILES` and `Y` columns |
| `data/processed/molecular_features.csv` | Extracted 2,055-feature molecular matrix |
| `data/processed/splits/scaffold_split.csv` | Scaffold split assignments |
| `data/processed/splits/random_split.csv` | Random split assignments for the random-split experiments |
| `models/XGBoost_scaffold_tuned.joblib` | Selected scaffold-trained XGBoost pipeline |
| `results/applicability_domain/applicability_domain_metadata.json` | Operational AD threshold and metadata |

Some later analysis scripts also use the saved scaffold-test predictions at `results/scaffold_evaluation/final_test/scaffold_test_predictions.csv` and the associated analysis outputs. These are generated by the relevant workflow scripts.

**Important:** Only load `.joblib` files from a trusted source. Deserializing untrusted pickle/joblib files can execute arbitrary code.

## Reproducing the workflow

Run commands from the repository root after installing dependencies and placing the raw dataset in `data/raw/CYP3A4_Veith.csv`.

### 1. Audit the dataset

```powershell
python src/data_audit.py
```

### 2. Extract molecular features

```powershell
python src/feature_extraction.py
```

This creates the processed molecular feature matrix and feature-extraction outputs.

### 3. Generate random and scaffold splits

```powershell
python src/data_splitting.py
```

### 4. Run scaffold-aware model selection

```powershell
python src/scaffold_model_selection.py
```

This performs grouped cross-validation on the scaffold-training partition and uses the scaffold-validation partition for model comparison. Do not use the held-out scaffold-test partition for model selection.

### 5. Evaluate on the independent scaffold test set

```powershell
python src/scaffold_test_evaluation.py
```

### 6. Assess applicability domain

```powershell
python src/applicability_domain.py
python src/evaluate_applicability_domain.py
```

### 7. Run interpretation analyses

After the scaffold model, test predictions, and feature/split files have been generated:

```powershell
python src/shap_analysis.py
python src/compound_level_shap_analysis.py
python src/morgan_bit_interpretation.py
```

Additional scripts cover baseline/random-split model training, hyperparameter experiments, error analysis, statistical comparisons, scaffold-cluster bootstrap analysis, Morgan fingerprint equivalence, and inference validation. See their docstrings and the reports in `docs/` and `results/` for their specific inputs and outputs.

## Run the prediction application

The app requires the local raw dataset, scaffold split, AD metadata, and selected model file listed above.

```powershell
streamlit run app.py
```

Streamlit will provide a local browser URL. For batch prediction, upload a CSV containing a column named `SMILES`. The app accepts up to 5,000 rows per batch and lets you download the result table.

A command-line single-molecule prediction is also available:

```powershell
python src/predict_compound.py "CCO"
```

## Reproducibility and validation artifacts

Important validation scripts include:

- `src/verify_morgan_equivalence.py`: checks whether the current RDKit Morgan generator reproduces the saved fingerprint matrix.
- `src/validate_scaffold_test_inference.py`: checks that single-compound feature generation and model inference reproduce saved scaffold-test predictions.
- `prepare_scaffold_test_batch.py` and `validate_batch_predictions.py`: prepare the held-out test batch and compare batch outputs against the saved test predictions and independently recomputed structural-similarity results.

The full batch validation reported:

- 1,941 of 1,941 held-out compounds processed successfully.
- Exact source-index and label agreement.
- Exact predicted-class agreement.
- Maximum absolute probability difference: 2.97737121624 × 10⁻⁸.
- Maximum absolute Tanimoto difference: 1.11022302463 × 10⁻¹⁶.
- Exact nearest training-reference index, reference label, and applicability-domain status agreement.

## Limitations

- This is a benchmark assay-label classification model, not a clinical drug-drug interaction predictor.
- External validation on an independent dataset and experimental confirmation have not been performed as part of this project.
- Model-estimated class probabilities have not been established as calibrated probabilities of experimental activity.
- SHAP explains the fitted model's outputs; it does not establish causal biochemical mechanisms.
- Morgan fingerprints are hashed representations and can contain bit collisions. A bit index should not be assigned a unique chemical meaning based on one example.
- The applicability-domain threshold measures structural similarity to the training reference chemical space. It is not a guarantee of prediction reliability.
- Scaffold-based evaluation tests generalization across the scaffold groups defined by this implementation; it does not guarantee performance across every possible chemical space or assay setting.

## References

1. Therapeutics Data Commons. **CYP P450 3A4 Inhibition, Veith et al.** Dataset description, task definition, dataset statistics, and license. [TDC ADME dataset page](https://tdcommons.ai/single_pred_tasks/adme/#cyp-p450-3a4-inhibition-veith-et-al).
2. Veith, H. et al. **Comprehensive characterization of cytochrome P450 isozyme selectivity across chemical libraries.** *Nature Biotechnology* 27, 1050–1055 (2009). [DOI: 10.1038/nbt.1581](https://doi.org/10.1038/nbt.1581).

## Author and project

Developed as a computational drug-discovery and cheminformatics project. The repository contains the analysis code, validation outputs, figures, and interactive inference application. Dataset and trained model artifacts must be obtained or generated separately as described above.

Sawan Choudhary
MSc Bioinformatics and Biotechnology

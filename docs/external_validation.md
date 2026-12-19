# External Validation: PubChem AID 1919971

## Purpose

The scaffold-trained CYP3A4 inhibition classifier was evaluated on an independently sourced PubChem/NCATS CYP3A4 qHTS dataset. This is a cross-assay external evaluation, not a direct replication of the Veith benchmark assay. The saved model was evaluated without retraining, hyperparameter tuning, or changing the classification threshold.

## External assay and source

- **Assay:** PubChem BioAssay AID 1919971, *qHTS for inhibitors of CYP3A4 against the NCATS DSHEA and TCM libraries*.
- **Depositor/source:** National Center for Advancing Translational Sciences (NCATS).
- **Target:** Cytochrome P450 3A4 (CYP3A4).
- **BioAssay type:** Confirmatory.
- **Primary publication:** Yasgar et al., *Quantitative Bioactivity Signatures of Dietary Supplements and Natural Products*, 2023, DOI: [10.1021/acsptsci.2c00194](https://doi.org/10.1021/acsptsci.2c00194), PMID 37200814.
- **PubChem record:** <https://pubchem.ncbi.nlm.nih.gov/bioassay/1919971>.
- **Downloaded source file:** `data/external/pubchem_AID_1919971.csv`.

PubChem describes this assay as a qHTS CYP3A4 inhibitor screen of NCATS dietary supplement/natural product and traditional Chinese medicine collections. The assay is not identical to the source assay underlying the Veith benchmark. Consequently, differences in tested chemical space, assay protocol, sample types, and label definitions may affect external performance.

## Curation and cohort construction

The downloaded file contained 964 substance records associated with 964 SIDs and 209 unique CIDs. A total of 209 records had resolvable, valid molecular structures and were carried into the structure-level curation workflow.

Chemical overlap screening was performed against the model-development dataset using canonical structure checks, RDKit standardization/parent and tautomer comparisons, connectivity checks, and Standard InChI comparisons. The combined audit flagged 29 records for identity, connectivity, standardization, or related structural review. These flags are conservative screening outcomes, not 29 confirmed exact duplicates. The remaining 180 records were treated as a **provisional clean set**. This screening does not prove exhaustive chemical independence: tautomer enumeration can be bounded, and structure standardization is not guaranteed to detect every form of chemical equivalence.

Three structure-resolved activator records from the provisional clean set were held out of the primary binary inhibitor evaluation and retained for a separate exploratory sensitivity analysis. The locked primary cohort therefore contained **177 compounds**:

| Primary cohort label | Compounds |
|---|---:|
| CYP3A4 inhibitor (Y=1) | 45 |
| Non-inhibitor (Y=0) | 132 |
| **Total** | **177** |

The primary cohort prevalence of Y=1 was 25.42%. Original PubChem outcome and phenotype fields were retained in the curated files.

### Operational label harmonisation

The external assay reports concentration-response information and PubChem activity outcomes. For this project, curve class and efficacy were used to define an operational binary label for records with numerical curve data: an inhibitory curve with curve class below zero and efficacy greater than 50% was assigned Y=1; records not meeting that project rule were assigned Y=0. Records with an inactive source phenotype and no numerical curve data were retained as Y=0. Activators were kept separate rather than treated as inhibitor-positive examples.

This is a project-specific harmonisation rule for comparison with a binary inhibition model. It should not be interpreted as a universal CYP3A4 inhibition criterion or as proof that all assay endpoints are interchangeable. In particular, some records carrying an inhibitor phenotype did not satisfy the project's curve/efficacy rule and were labelled Y=0; the original phenotype and PubChem outcome remain available for sensitivity analyses.

## Evaluation protocol

- Model: saved scaffold-trained `XGBoost_scaffold_tuned.joblib`.
- Feature generation: the same seven molecular descriptors and 2,048-bit Morgan fingerprint (radius 2, chirality enabled) used during model development.
- Classification threshold: the existing 0.5 threshold was retained.
- No external-cohort retraining, threshold optimisation, or hyperparameter tuning was performed.
- Applicability-domain comparison used the 8,555 compounds in the scaffold-training reference set and the previously defined Tanimoto threshold of 0.306122.
- The evaluation used the locked 177-compound primary cohort.

## Primary external results

<em>n = 177; Y=1 = 45; Y=0 = 132.</em>

| Metric | External result |
|---|---:|
| Accuracy | 0.7627 |
| Balanced accuracy | 0.5333 |
| Precision | 1.0000 |
| Recall / sensitivity | 0.0667 |
| Specificity | 1.0000 |
| F1-score | 0.1250 |
| ROC-AUC | 0.7839 |
| Average precision | 0.6124 |
| Matthews correlation coefficient | 0.2249 |

Confusion matrix (rows = true class; columns = predicted class):

| | Predicted non-inhibitor | Predicted inhibitor |
|---|---:|---:|
| True non-inhibitor | 132 | 0 |
| True inhibitor | 42 | 3 |

The model identified only 3 of the 45 labelled inhibitors at the unchanged 0.5 threshold. Thus, despite a ROC-AUC of 0.7839, the fixed-threshold sensitivity was low (6.67%). Accuracy (76.27%) was only modestly above the majority-class baseline of 74.58% (132/177). The external result should therefore not be described as strong inhibitor classification performance. The ROC-AUC indicates some ranking discrimination, while the selected operating threshold produced many false negatives.

Reported 95% intervals from the compound-level stratified bootstrap include: accuracy 0.7458–0.7797; balanced accuracy 0.5000–0.5667; ROC-AUC 0.6983–0.8628; average precision 0.4981–0.7373; and MCC 0.0000–0.3208. These intervals quantify sampling variability under the resampling procedure, not uncertainty arising from assay differences, label harmonisation, or external chemical coverage.

## Applicability-domain subgroup analysis

| Similarity group | n | Y=1 | Y=0 | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Below reference threshold | 63 | 17 | 46 | 0.0000 | 0.8286 |
| Within reference threshold | 114 | 28 | 86 | 0.1071 | 0.7689 |

The weak fixed-threshold recall was not confined to compounds below the training-reference similarity threshold: recall was also low within the reference-coverage group. These subgroup results are exploratory, based on modest sample sizes, and do not establish that the applicability-domain threshold predicts reliability.

## Definitive PubChem outcome sensitivity analysis

A secondary analysis restricted evaluation to the 137 primary-cohort compounds with definitive PubChem activity outcomes (24 active and 113 inactive), excluding inconclusive outcomes.

| Metric | Definitive-outcome subset |
|---|---:|
| n | 137 |
| Accuracy | 0.8394 |
| Balanced accuracy | 0.5417 |
| Recall / sensitivity | 0.0833 |
| Specificity | 1.0000 |
| F1-score | 0.1538 |
| ROC-AUC | 0.8407 |
| Average precision | 0.6521 |
| Matthews correlation coefficient | 0.2641 |

The confusion matrix was TN=113, FP=0, FN=22, TP=2. This is a secondary sensitivity analysis and does not replace the primary 177-compound evaluation.

## Separate activator analysis

Three provisional-clean activator records were excluded from the primary binary inhibitor evaluation. All three received predicted non-inhibitor classifications at the 0.5 threshold. This is a descriptive three-compound sensitivity check only; the model was not trained to distinguish activators as a separate class, and no performance claim about activator recognition is warranted.

## Interpretation and limitations

1. **Cross-assay evaluation:** PubChem AID 1919971 is an NCATS qHTS CYP3A4 assay, whereas the model was trained on the Veith benchmark. Assay format, substrate conditions, source compounds, and endpoint definitions differ.
2. **Label harmonisation:** The binary labels were operationally derived from available assay fields. The project rule is not a universal biological definition of CYP3A4 inhibition. Inconclusive outcomes and discordant phenotype/curve information remain important sources of uncertainty.
3. **Small external cohort:** The locked primary cohort contains 177 compounds and only 45 positives. Precision and subgroup estimates are therefore sensitive to small changes in individual predictions.
4. **Low sensitivity at the fixed threshold:** The unchanged 0.5 threshold identified 3/45 inhibitors. External threshold tuning was intentionally not performed because it would use the external evaluation labels to optimise the reported model.
5. **Chemical-independence audit:** The 29 flagged structures were excluded from the primary cohort, but the 180 records without detected flags are only provisionally independent. Standardisation and tautomer searches cannot guarantee detection of every chemically equivalent structure.
6. **Applicability domain:** Tanimoto similarity is a structural-coverage measure, not a probability of prediction correctness. The subgroup analysis did not show that poor recall was solely due to low reference similarity.
7. **Calibration:** Probability calibration was not assessed. Model scores must not be interpreted as calibrated clinical probabilities.
8. **Biological and clinical scope:** The model predicts benchmark assay labels. It does not establish experimental CYP3A4 inhibition, clinical drug-drug interaction risk, pharmacokinetic impact, or patient outcomes. No wet-lab validation was performed.

## Reproducibility files

The external-validation scripts, curated cohort, audit tables, prediction outputs, metrics, and plots are stored under `results/external_validation/`. Main scripts in the repository root include:

- `inspect_pubchem_external.py`
- `curate_pubchem_external.py`
- `audit_standardized_external_overlap.py`
- `audit_inchi_external_overlap.py`
- `combine_external_overlap_audits.py`
- `lock_external_validation_cohort.py`
- `evaluate_external_pubchem.py`
- `evaluate_activator_sensitivity.py`

The locked primary cohort and activator sensitivity cohort are stored under `results/external_validation/pubchem_AID_1919971_curation/locked_cohort/`. Main evaluation outputs and the text report are stored under `results/external_validation/pubchem_AID_1919971_evaluation/`.

## References

1. PubChem. **AID 1919971: qHTS for inhibitors of CYP3A4 against the NCATS DSHEA and TCM libraries.** <https://pubchem.ncbi.nlm.nih.gov/bioassay/1919971>
2. Yasgar A, et al. **Quantitative Bioactivity Signatures of Dietary Supplements and Natural Products.** *ACS Pharmacology & Translational Science*. 2023;6(5):683–701. DOI: [10.1021/acsptsci.2c00194](https://doi.org/10.1021/acsptsci.2c00194). PMID: [37200814](https://pubmed.ncbi.nlm.nih.gov/37200814/).

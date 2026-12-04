
# CYP3A4 Inhibition Prediction

## Project Overview

This project aims to develop a machine learning-based classification model to predict whether a small molecule inhibits the CYP3A4 enzyme based on its chemical structure.

CYP3A4 is an important drug-metabolizing enzyme belonging to the cytochrome P450 family. Its inhibition can affect drug metabolism and contribute to drug-drug interactions.

## Research Objective

To develop and evaluate machine learning models for predicting CYP3A4 inhibition using molecular structure-derived features.

## Dataset

- Dataset: CYP3A4_Veith
- Source: Therapeutics Data Commons (TDC)
- Input: Molecular SMILES
- Output: CYP3A4 inhibition classification

Dataset characteristics and class distribution will be examined during data auditing.

## Methodology

1. Dataset acquisition and inspection
2. Data cleaning and preprocessing
3. Molecular feature extraction using RDKit
4. Machine learning model development
5. Model training and testing
6. Performance evaluation
7. Molecular feature interpretation

## Machine Learning Models

- Logistic Regression
- Random Forest
- Support Vector Machine
- XGBoost

## Evaluation

Models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Random and chemical scaffold-based evaluation will be considered.

## Tools and Technologies

- Python
- RDKit
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Git and GitHub

## Project Status

Currently in the environment setup and dataset acquisition stage.

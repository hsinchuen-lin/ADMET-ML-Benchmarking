# ADMET Machine Learning Benchmarking

**A comparative study of molecular representations, class imbalance handling strategies, and machine learning algorithms for ADMET property prediction.**

## Overview

Accurate prediction of absorption, distribution, metabolism, excretion, and toxicity (ADMET) properties is essential for evaluating drug candidates during early-stage drug discovery. Machine learning provides computational approaches for predicting these properties, but model performance can be influenced by molecular representations, class imbalance, algorithm selection, and evaluation strategies.

This repository contains three related experimental studies investigating:

1. **Molecular Representation Comparison:** Evaluating molecular fingerprints, physicochemical descriptors, and hybrid representations for ADMET prediction.
2. **Class Imbalance Handling Comparison:** Investigating the effects of different imbalance handling strategies on classification performance.
3. **Machine Learning Model Comparison:** Benchmarking conventional machine learning algorithms across ADMET classification and regression tasks.

The three studies use different datasets and experimental protocols where applicable. Their results are therefore presented separately rather than treated as directly comparable benchmarks.

---

## 1. Molecular Representation Comparison

**Dataset:** Therapeutics Data Commons (TDC) ADMET  
**Tasks:** 31 classification and 10 regression endpoints  
**Model:** XGBoost

This study evaluates how different molecular encoding methods influence ADMET prediction performance.

### Molecular Representations

The following representations were evaluated:

- **ECFP4:** Extended-Connectivity Fingerprints (radius = 2, 2048 bits)
- **FCFP4:** Functional-Class Fingerprints (classification only)
- **MACCS Keys:** Structural key-based fingerprints
- **RDKit Descriptors:** Physicochemical and topological molecular descriptors
- **ECFP4 + RDKit:** Hybrid structural and descriptor-based representation
- **MACCS + RDKit:** Hybrid structural and descriptor-based representation

An additional classification experiment compared ECFP4 + RDKit and RDKit + ECFP4 to investigate differences between feature concatenation configurations.

### Key Findings

- Descriptor-containing representations generally outperformed fingerprint-only approaches.
- **ECFP4 + RDKit** achieved the highest mean classification ROC-AUC (0.832) and PR-AUC (0.651).
- **MACCS + RDKit** achieved the highest mean classification F1 score (0.564) and MCC (0.439).
- For regression, ECFP4 + RDKit achieved the highest mean R² (0.378) and Spearman correlation (0.674) among the evaluated encoding methods.
- Feature concatenation configurations produced comparable ROC-AUC and PR-AUC values, although differences in F1 and MCC were observed. Because the configurations underwent independent hyperparameter optimization, these differences could not be attributed solely to feature column order.

---

## 2. Class Imbalance Handling Comparison

**Dataset:** TDC ADMET  
**Tasks:** 31 binary classification endpoints  
**Model:** XGBoost  
**Molecular Representation:** ECFP4 + RDKit

This study investigates the effects of class imbalance handling strategies on ADMET classification performance.

### Compared Strategies

Four experimental configurations were evaluated:

- **Baseline:** Training without explicit class imbalance correction
- **Scale Positive Weight:** Adjusting positive-class contributions using `scale_pos_weight`
- **Sample Weighting:** Assigning class-dependent instance weights based on class frequencies
- **SMOTE:** Generating synthetic minority-class samples using interpolation in molecular feature space

### Key Findings

- Sample weighting achieved the highest average Recall (0.626), F1 score (0.615), and MCC (0.457).
- Compared with baseline training, sample weighting significantly improved Recall, F1 score, and MCC after Holm correction.
- Improvements in positive-class detection were accompanied by reduced Precision.
- ROC-AUC and PR-AUC did not change significantly between baseline and sample-weighted models.
- Greater class imbalance was associated with larger improvements in F1 score following sample weighting (Spearman ρ = 0.640, p < 0.001), although this association should be interpreted as exploratory.

Based on its favorable average performance and statistically significant improvements over baseline in Recall, F1, and MCC, sample weighting was selected for subsequent classification experiments within the evaluated framework.

---

## 3. Machine Learning Model Comparison

**Dataset:** admetSAR 3.0  
**Tasks:** 84 classification and 7 regression endpoints  
**Molecular Representation:** ECFP4 + RDKit

This study benchmarks six machine learning algorithms for ADMET classification and regression and examines how class-balanced sample weighting influences classification performance.

### Evaluated Algorithms

| Algorithm | Classification | Regression |
|---|---|---|
| XGBoost | XGBoost Classifier | XGBoost Regressor |
| Random Forest | Random Forest Classifier | Random Forest Regressor |
| LightGBM | LightGBM Classifier | LightGBM Regressor |
| Linear Models | Logistic Regression | Ridge Regression |
| Multilayer Perceptron | MLP Classifier | MLP Regressor |
| Support Vector Machine | SVM Classifier | Support Vector Regression |

### Classification Results

- Tree-based ensemble models generally demonstrated stronger predictive performance than the evaluated linear, neural network, and kernel-based approaches.
- XGBoost achieved the highest overall mean classification performance in the baseline comparison, with ROC-AUC of 0.853, PR-AUC of 0.739, F1 score of 0.643, and MCC of 0.501.
- After sample weighting, XGBoost achieved a mean ROC-AUC of 0.854, F1 score of 0.673, and MCC of 0.512.
- Sample weighting improved F1 and MCC for several algorithms, particularly Random Forest and Logistic Regression.
- In contrast, SVM performance deteriorated following sample weighting, suggesting that imbalance correction may require algorithm-specific optimization.

### Regression Results

- Tree-based ensemble models generally achieved stronger regression performance across the evaluated endpoints.
- XGBoost and Random Forest achieved the best performance for several ADMET properties, although the leading algorithm varied by endpoint and evaluation metric.
- Mean residence time (MRT) and elimination half-life (T1/2) remained particularly challenging, with negative mean R² values across the evaluated models.

---

## Experimental Methodology

### Molecular Feature Generation

Molecular structures were represented using SMILES strings. Molecular fingerprints and physicochemical descriptors were generated using RDKit.

Hybrid representations were constructed by concatenating molecular fingerprints with RDKit descriptors.

### Data Splitting

Bemis–Murcko scaffold-based splitting was used to reduce structural overlap between training and evaluation subsets.

Two experimental evaluation protocols were used:

- **Molecular Representation and Class Imbalance Comparisons:** Five-fold scaffold-based cross-validation with a fixed random seed.
- **Machine Learning Model Comparison:** Five predefined scaffold-based train/validation/test splits using random seeds 7, 17, 27, 37, and 47.

### Hyperparameter Optimization

Hyperparameters were optimized using Optuna with 10 trials per optimization procedure.

- **Classification:** ROC-AUC was used as the optimization objective.
- **Regression:** RMSE was used as the optimization objective in the machine learning model comparison.

### Evaluation Metrics

**Classification Metrics**

- ROC-AUC
- PR-AUC (Average Precision)
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

**Regression Metrics**

- Coefficient of Determination (R²)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Spearman's Rank Correlation Coefficient

Statistical analyses included Friedman tests, paired Wilcoxon signed-rank tests, Holm correction for multiple comparisons, and Spearman correlation analyses where applicable.

---

## Repository Structure

```text
ADMET-ML-Benchmarking/
│
├── 01_Molecular_Encoding/
│   ├── code/
│   ├── results/
│   └── figures/
│
├── 02_Class_Imbalance/
│   ├── code/
│   ├── results/
│   └── figures/
│
├── 03_Model_Comparison/
│   ├── code/
│   ├── results/
│   └── figures/
│
└── README.md
```

Each experimental module is organized into:

- `code/` — Python scripts for model training, evaluation, statistical analysis, and visualization.
- `results/` — Selected experimental outputs and performance summaries.
- `figures/` — Figures illustrating model comparisons and evaluation results.

---

## Installation and Dependencies

The experiments were developed in Python using the following major libraries:

- RDKit
- NumPy
- pandas
- SciPy
- scikit-learn
- XGBoost
- LightGBM
- Optuna
- imbalanced-learn
- Matplotlib
- Seaborn

The exact package versions and execution environments may differ between experimental modules.

## Datasets

Two ADMET data sources were used:

**1. Therapeutics Data Commons (TDC)**

- Website: https://tdcommons.ai/
- Used for molecular representation and class imbalance handling comparisons.

**2. admetSAR 3.0**

- Website: https://lmmd.ecust.edu.cn/admetsar3/
- Used for machine learning model comparisons.

The experimental studies use distinct dataset collections and evaluation protocols. Original datasets are not included in this repository; data should be obtained from the corresponding sources, subject to their usage terms.

---

## Reproducibility

The repository organizes the experimental implementations and selected results into separate modules.

Reproducing the reported experiments requires consistent molecular preprocessing, scaffold assignments, hyperparameter search configurations, and evaluation procedures.

Detailed environment specifications, data preparation instructions, and execution commands will be documented as the repository is finalized.

---

## References

1. Huang, K., et al. (2021). *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.*

2. Gu, Y., et al. (2024). *admetSAR3.0: A Comprehensive Platform for Exploration, Prediction and Optimization of Chemical ADMET Properties.* Nucleic Acids Research, 52(W1), W432–W438. https://doi.org/10.1093/nar/gkae298


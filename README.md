# Pfizer HCP Segmentation with Data Science

Academic consulting project developed at **Tecnológico de Monterrey CDMX** in collaboration with **Pfizer** as external industry partner · 2026

---

## Overview

This project builds a machine learning pipeline to classify ~20,900 Healthcare Professionals (HCPs) into three commercial segments — **SEG_A**, **SEG_B**, and **SEG_C** — based on their likelihood to prescribe Velsipity, a medication for ulcerative colitis.

The dataset contains 86 weeks of longitudinal prescription and commercial interaction data aggregated to one row per physician (1.8M raw records → 20,931 HCPs, 272 features). Of these, 11,899 carry known segment labels used for training and evaluation; the remaining 9,032 are unlabeled.

### Solution architecture

The final solution is a **two-stage hierarchical pipeline**:

| Stage | Model | Task | Macro F1 |
|---|---|---|---|
| Stage 1 | XGBoost | SEG_A vs SEG_BC | 0.78 (binary) |
| Stage 2 | LightGBM | SEG_B vs SEG_C | 0.65 (binary) |
| **End-to-end** | **XGBoost + LightGBM** | **3-class** | **0.70** |

The hierarchical decomposition was motivated by statistical evidence that the A/BC boundary is ~22× stronger than the B/C boundary — training a single three-class model produces conflicting gradients and achieves only macro F1 = 0.60.

---

## Repository Structure

```
pfizer-hcp-segmentation/
│
├── mmd_separability_analysis.ipynb       # MMD permutation test — B/C distributional distance
├── bc_separability_analysis.ipynb        # Full B/C separability analysis (KS, XGB, UMAP)
├── naive_bayes_hcp_segmentation.ipynb    # Sprint 3 — Naïve Bayes baseline with feature selection
├── stage1_model_selection.ipynb          # Sprint 4/5 — 9 models compared for SEG_A vs SEG_BC
├── stage2_model_selection.ipynb          # Sprint 5 — 7 models compared for SEG_B vs SEG_C
│
└── requirements.txt
```

---

## Notebooks — Reading Order

The notebooks follow the project's analytical progression and are designed to be read in this order:

### 1. `mmd_separability_analysis.ipynb`
Implements a **Maximum Mean Discrepancy (MMD) permutation test** (500 iterations, RBF kernel, PCA to 50 components) to measure the distributional distance between all three segment pairs. The B/C MMD² (0.0028) is ~22× smaller than the A/B and A/C distances (~0.062), providing the primary statistical justification for merging SEG_B and SEG_C in the winning model.

### 2. `bc_separability_analysis.ipynb`
Provides five complementary analyses of the B/C boundary: KS tests across 100 features (40% indistinguishable vs 6% for A/B), a dedicated XGBoost binary classifier (AUC = 0.69), PCA and UMAP projections, overlap zone analysis (25% of B/C physicians fall in the ambiguous prediction zone), and a cross-class nearest-neighbor visualization. Together, these confirm that the B/C boundary is statistically detectable but practically unlearnable.

### 3. `naive_bayes_hcp_segmentation.ipynb`
Sprint 3 individual contribution. A **GaussianNB classifier** with mutual information feature selection (K=20) and GridSearchCV tuning, achieving accuracy 63.8% and macro F1 = 0.48. While limited by the independence assumption, this analysis identified ORAL prescription volume and Brand 3 claims as the primary segmentation signals — consistent with the final SHAP analysis.

### 4. `stage1_model_selection.ipynb`
Sprint 4/5. Compares **9 models** (XGBoost, LightGBM, CatBoost, Random Forest, Gradient Boosting, Logistic Regression, SVM, Soft Voting Ensemble, Stacking Ensemble) on the binary SEG_A vs SEG_BC task. All boosting models converge tightly (macro F1 0.778–0.786), confirming the A/BC signal is strong and approximately saturated. **XGBoost was selected** for Stage 1 due to the negligible ensemble gain and lower operational complexity.

### 5. `stage2_model_selection.ipynb`
Sprint 5. Fixes Stage 1 (XGBoost) and explores **7 models** for Stage 2 (SEG_B vs SEG_C). **LightGBM wins** (Stage 2 macro F1 = 0.654, end-to-end macro F1 = 0.70), with its leaf-wise growth strategy outperforming depth-wise boosting on the subtle B/C boundary. SHAP analysis reveals that temporal trend features (`_corr` suffix) dominate Stage 2, while Stage 1 is driven by total prescription volume.

---

## Key Results

### Full model comparison across all sprints

| Model | SEG_A F1 | SEG_B F1 | SEG_C F1 | Macro F1 |
|---|---|---|---|---|
| XGBoost BC Merge *(primary recommendation)* | 0.80 | 0.75 (BC) | — | **0.78** |
| **XGBoost + LightGBM pipeline** *(3-class)* | 0.80 | 0.69 | 0.60 | **0.70** |
| Ensemble (LR + XGB) | 0.80 | 0.56 | 0.40 | 0.61 |
| XGBoost (3-class) | 0.78 | 0.59 | 0.44 | 0.60 |
| Random Forest | 0.78 | 0.59 | 0.37 | 0.58 |
| Logistic Regression | 0.77 | 0.53 | 0.42 | 0.58 |
| Naïve Bayes | 0.83 | 0.38 | 0.13 | 0.48 |

### Most important features (SHAP — XGBoost Stage 1)

The dominant predictor is `ORAL_TRX_sum` (total oral therapy prescriptions), with a mean |SHAP| value ~3× larger than the second-ranked feature (`N_CLMBRAND3_sum`). Temporal trend features (`_corr` suffix) are most important for Stage 2.

---

## Data

The datasets used in this project were provided by Pfizer under a confidentiality agreement and are **not included in this repository**.

To reproduce the analysis, the following files are required:

| File | Description |
|---|---|
| `doctors_processed.csv` | 20,931 HCPs × 272 features, aggregated from 1.8M weekly records |

Place the file in a folder called `Pfizer/` in your Google Drive root and update the `DATA_PATH` variable in each notebook:

```python
DATA_PATH = "/content/drive/MyDrive/Pfizer/doctors_processed.csv"
```

---

## Reproducibility

The dataset used in this project was provided by Pfizer under a confidentiality agreement and **cannot be shared publicly**. As a result, the notebooks cannot be re-run without access to the original data.

All notebooks include **pre-saved outputs** (classification reports, confusion matrices, ROC curves, SHAP plots) and can be read in full without executing any code. `stage1_model_selection.ipynb` in particular takes 8+ hours to run and is intended for review only.

---

## Tech Stack

```
Python 3.10  ·  XGBoost  ·  LightGBM  ·  CatBoost  ·  scikit-learn
pandas  ·  NumPy  ·  SHAP  ·  UMAP  ·  matplotlib  ·  seaborn  ·  plotly
```

---

## Methodology

This project follows the **CRISP-DM** framework across 5 sprints:

1. **Sprint 1** — Business & data understanding, CRISP-DM framing, EDA on NBRx variables
2. **Sprint 2** — Feature engineering: 6 temporal aggregations per variable (sum, mean, std, max, last value, correlation with time), collapsing 1.8M rows to one row per HCP
3. **Sprint 3** — Individual model training (Naïve Bayes, Logistic Regression, Random Forest, XGBoost)
4. **Sprint 4** — Statistical separability analysis (MMD, KS tests), ensemble methods, binary merge strategy
5. **Sprint 5** — Hierarchical pipeline, Stage 2 model selection, final delivery to Pfizer

---

## Authors

**David Axel Rodríguez Botello** · José Pablo Bautista Tapia · Max Asiel Martínez De la Huerta · Ethan Ordaz Guzmán · Héctor Sánchez García

Tecnológico de Monterrey CDMX · MA3001B · 2026

# Student Dropout Prediction with Random Forest

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20ID%3D697-1B4332)](#dataset)
[![Task](https://img.shields.io/badge/Task-Binary%20Classification-40916C)](#methodology)

An applied machine learning study comparing a **single Entropy-based Decision Tree baseline** against a **Random Forest ensemble** for identifying students at risk of dropping out of higher education. The pipeline emphasizes domain-aware categorical preprocessing, leak-free stratified evaluation, Out-of-Bag (`OOB`) stability analysis, MDI vs. Permutation feature importance validation, `GridSearchCV` optimization, and an ablation experiment evaluating early-warning limitations.

---

## Author

- **Name:** Andi Tridiyanto
- **Student ID (NIM):** `221240001331`

---

## Dataset

- **Source:** *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository, ID=`697`, `dataset.csv`)
- **Size:** `4,424` student records × `35` columns (`34` features across academic performance, demographics, financial status, and macroeconomic indicators)
- **Data Quality:** `0` explicit missing values and `0` duplicate records
- **Target Formulation (Binary Mapping):**
  - Original classes: `Graduate` (`2,209` / `49.93%`), `Dropout` (`1,421` / `32.12%`), `Enrolled` (`794` / `17.95%`)
  - Binary target: **`Dropout` (`1`)** = `1,421` (`32.12%`) vs. **`Non-Dropout` (`0`, `Graduate` + `Enrolled`)** = `3,003` (`67.88%`)
- **Semantic Feature Audit:** Although all `34` input features are stored as numeric types (`int64` / `float64`), `9` features represent **nominal categorical codes** (`Marital status`, `Application mode`, `Course`, `Previous qualification`, `Nacionality`, `Mother's/Father's qualification`, and `Mother's/Father's occupation`) and are properly One-Hot Encoded to avoid arbitrary ordinal splits, yielding **`233` encoded features**.

---

## Methodology

1. **Leak-Free Preprocessing & Splitting**
   - Stratified `80:20` train-test split (`3,539` train / `885` test, `random_state=42`).
   - Imputation and `OneHotEncoder(drop=None, handle_unknown="ignore")` are wrapped inside a `ColumnTransformer` + `Pipeline` fit strictly on training folds.
2. **Baseline Model — Single Decision Tree**
   - Unpruned `DecisionTreeClassifier(criterion="entropy", random_state=42)` to establish a high-variance reference point aligned with Information Gain.
3. **Ensemble Model — Random Forest & Out-of-Bag Stability**
   - `RandomForestClassifier(n_estimators=100, criterion="entropy", oob_score=True, random_state=42)`.
   - Evaluates `oob_score_` against hold-out test accuracy and tracks OOB stability across `n_estimators = 10..300`.
4. **Feature Importance Analysis**
   - Top-5 ranking via **Entropy-based MDI**, validated against **Permutation Importance** (`scoring="f1"`, `n_repeats=15`) on the hold-out test set.
5. **Hyperparameter Optimization**
   - `GridSearchCV` with 5-Fold `StratifiedKFold` (`scoring="f1"`) across `48` configurations (`240` model fits):
     - `n_estimators ∈ [50, 100, 200, 300]`
     - `max_depth ∈ [6, 10, 15, None]`
     - `max_features ∈ ["sqrt", "log2", 0.3]`
6. **Limitation Ablation Study**
   - Re-trains the tuned Random Forest **without second-semester curricular features** to quantify true early-warning performance before end-of-year academic records become available.

---

## Key Results (Hold-out Test Set, `n = 885`)

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Overfitting Gap (Acc) | OOB Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Baseline) | 100.00% | 83.39% | 74.20% | 73.94% | 74.07% | 0.8090 | 0.6323 | +16.61% | — |
| Random Forest (Default, `n=100`) | 100.00% | 88.02% | **89.38%** | 71.13% | 79.22% | 0.9244 | **0.8968** | +11.98% | 86.75% |
| **Random Forest (Tuned)** | **99.97%** | **88.02%** | 85.60% | **75.35%** | **80.15%** | **0.9280** | 0.8929 | **+11.95%** | **87.00%** |
| Ablation (No 2nd-Sem Features) | 99.94% | 85.88% | 84.42% | 68.66% | 75.73% | 0.9022 | 0.8607 | +14.07% | — |

- **Best Hyperparameters:** `n_estimators=50`, `max_depth=None`, `max_features=0.3` (Mean 5-Fold CV F1: `0.7771 ± 0.0197`). Notably, `max_features=0.3` dominates all Top-5 CV configurations because `sqrt(233) ≈ 15` under-samples informative columns in the sparse One-Hot space. Increasing trees to `n_estimators=300` yields a nearly identical CV F1 (`0.7769`) with lower fold variance (`± 0.0132`).
- **Financial Signal:** Permutation Importance elevates `Tuition fees up to date` from `#5` in MDI (`4.41%`) to **`#2` (`0.0528`)**, nearly tying `Curricular units 2nd sem (approved)` (`0.0528`).
- **Empirical Limitation:** Removing second-semester features drops recall by **`-6.69` percentage points** (`+19` additional false negatives) and F1 by **`-4.42` pp**. Additionally, grouping `794` active `Enrolled` students into `Non-Dropout` introduces potential *right-censoring* label noise.

---

## Visual Summary

| Overfitting Gap & DT vs. RF Comparison | Top-5 Feature Importance (MDI vs. Permutation) |
| :---: | :---: |
| ![DT vs RF Overfitting Gap](figures/fig2_dt_vs_rf_overfitting.png) | ![Top-5 Feature Importance](figures/fig4_top5_feature_importance.png) |

| GridSearchCV Tuning Curves | Confusion Matrices & Precision-Recall Curves |
| :---: | :---: |
| ![GridSearchCV Results](figures/fig5_gridsearch_results.png) | ![Confusion Matrices and PR Curves](figures/fig6_confusion_matrices_pr.png) |

---

## Repository Structure

```text
.
├── data/
│   └── dataset.csv                                     # Raw UCI ID=697 dataset
├── figures/
│   ├── fig1_eda_student_target.png                     # Target breakdown & academic distribution
│   ├── fig2_dt_vs_rf_overfitting.png                   # Overfitting gap dumbbell & test metrics
│   ├── fig3_oob_error_analysis.png                     # OOB vs. test set & tree-count stability
│   ├── fig4_top5_feature_importance.png                # Top-5 Entropy MDI vs. Permutation Importance
│   ├── fig5_gridsearch_results.png                     # CV F1 curves & tuning delta
│   └── fig6_confusion_matrices_pr.png                  # Confusion matrices & PR curves
├── notebooks/
│   └── Praktikum_Random_Forest_Andi_221240001331.ipynb # Executed notebook with all outputs
├── results/
│   └── metrics.json                                    # Verified experiment metrics (JSON)
├── Laporan_Praktikum_Random_Forest_Andi_221240001331.docx
├── Laporan_Praktikum_Random_Forest_Andi_221240001331.md
├── .gitignore
└── README.md
```

---

## Reproducibility

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/Praktikum_Random_Forest_Andi_221240001331.ipynb
```

All random processes use `RANDOM_STATE = 42` (`scikit-learn 1.6.1`, `pandas 2.3.3`, `numpy 2.1.3`).

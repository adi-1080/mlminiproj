# SUPPORT2 Dataset - Complete Machine Learning Classification Pipeline

## 📌 Overview

This repository contains a **complete, production-quality machine learning pipeline** for binary classification on the SUPPORT2 dataset. The pipeline predicts patient mortality and implements industry best practices for data preprocessing, model training, evaluation, and explainability.

### Key Features
- ✅ **Proper Data Handling:** Leakage prevention, stratified splitting
- ✅ **Advanced Preprocessing:** ColumnTransformer with proper pipelines
- ✅ **Class Imbalance:** SMOTE for balanced training
- ✅ **Multiple Models:** Logistic Regression, SVM, Random Forest, XGBoost, Gradient Boosting
- ✅ **Hyperparameter Tuning:** GridSearchCV with cross-validation
- ✅ **Comprehensive Evaluation:** 5+ metrics, confusion matrices, ROC curves
- ✅ **Explainability:** Feature importance + SHAP explanations
- ✅ **Production-Ready:** Clean, documented, modular code

---

## 🎯 Results Summary

### Best Model: **XGBoost**
| Metric | Score |
|--------|-------|
| ROC-AUC | **0.8550** |
| Accuracy | 78.86% |
| Precision | 84.45% |
| Recall | 84.52% |
| F1-Score | 0.8448 |

### Model Comparison
```
Rank  Model                  ROC-AUC  Accuracy  F1-Score
────────────────────────────────────────────────────────
 🥇   XGBoost               0.8550   78.86%    0.8448
 🥈   Gradient Boosting     0.8526   79.08%    0.8467
 🥉   Random Forest         0.8511   78.25%    0.8365
 4th  Logistic Regression   0.8398   75.51%    0.8035
 5th  SVM                   0.7959   74.96%    0.8151
```

---

## 📊 Dataset Information

| Property | Value |
|----------|-------|
| **Total Samples** | 9,105 |
| **Features** | 42 (38 after removing leakage, 53 after encoding) |
| **Target** | `death` (0=survived, 1=died) |
| **Data Types** | Numerical (31) + Categorical (7 → 22 after encoding) |
| **Class Distribution** | ~32% survived (2,904), ~68% died (6,201) |
| **Train/Test Split** | 80/20 with stratification |

### Top 10 Important Features (XGBoost)
1. DNR: No DNR (32.64%) - Strong protective factor
2. Cancer: No (7.91%) - Protective factor
3. Sex: Male (4.05%) - Demographic factor
4. Income: Under $11k (3.85%) - Socioeconomic indicator
5. Disease Group: CHF (3.34%) - Heart failure severity
6. Number of Comorbidities (2.69%) - Health complexity
7. ADL (Surrogate) (2.57%) - Functional status
8. Cancer: Yes (2.19%) - Risk factor
9. ADL Combined (2.05%) - Activity of daily living
10. Disease Class: COPD/CHF/Cirrhosis (1.76%) - Disease category

---

## 🚀 Quick Start

### Option 1: Run Complete Pipeline
```bash
# Install dependencies
pip install scikit-learn xgboost shap imbalanced-learn pandas numpy matplotlib seaborn

# Run full pipeline
python support2_ml_pipeline.py
```
**Duration:** ~2-3 minutes | **Output:** All visualizations and analysis

### Option 2: Run Fast Version
```bash
python support2_pipeline_fast.py
```
**Duration:** ~30-60 seconds | **Output:** Essential results

### Option 3: Use Pre-generated Results
```python
import pandas as pd

metrics = pd.read_csv('03_metrics.csv')
features = pd.read_csv('07_feature_importance.csv')
print(metrics.sort_values('ROC-AUC', ascending=False))
```

---

## 📁 Project Structure

```
.
├── README.md                          # Main documentation
├── PIPELINE_SUMMARY.md                # Comprehensive guide
├── QUICK_REFERENCE.md                 # Quick lookup
│
├── Code
│   ├── support2_ml_pipeline.py         # Full pipeline (5 models)
│   └── support2_pipeline_fast.py       # Optimized version (4 models)
│
├── Results
│   ├── 03_model_comparison_metrics.csv  # Performance metrics
│   └── 07_feature_importance.csv      # Feature scores
│
└── Visualizations
    ├── 01_eda_missing_values.png      # EDA: Missing values & target distribution
    ├── 02_eda_numerical_distributions.png  # Numerical feature distributions
    ├── 04_confusion_matrices.png      # Model diagnostics
    ├── 05_roc_curves.png              # ROC analysis
    ├── 06_feature_importance.png      # Top 15 features (XGBoost, Random Forest)
    ├── 08_shap_summary.png            # SHAP global explainability
    ├── 09_shap_waterfall_sample.png   # SHAP local explanation
    └── 10_model_performance_comparison.png  # Performance dashboard
```

---

## 🔧 Pipeline Architecture

### Data Preprocessing Flow
```
Raw Data
  ├─ Drop leakage columns (surv2m, surv6m, prg2m, prg6m)
  ├─ Separate numerical and categorical features
  ├─ Numerical (31): Median imputation → StandardScaler
  ├─ Categorical (7→22): Mode imputation → OneHotEncoder (drop='first')
  └─ Output: 53 features ready for modeling
```

### Model Training Flow
```
Training Data
  ├─ Train-Test Split (80-20, stratified)
  ├─ SMOTE for class balance
  ├─ GridSearchCV with StratifiedKFold (k=3)
  ├─ Hyperparameter optimization
  └─ Select best model based on ROC-AUC
```

### Evaluation Strategy
```
Test Set (untouched)
  ├─ Accuracy, Precision, Recall, F1-Score
  ├─ ROC-AUC (best for imbalance)
  ├─ Confusion matrices
  ├─ Feature importance
  └─ SHAP explanations
```

---

## 🎓 Key Innovations

### Why XGBoost Won?
- **Powerful Ensemble:** Gradient boosting with optimal hyperparameters
- **Feature Interactions:** Captures complex non-linear relationships
- **Regularization:** Built-in L1/L2 prevents overfitting
- **High Performance:** Best ROC-AUC (0.8550) with balanced precision/recall
- **Robust to Missing Data:** Native handling of missing values

### SMOTE for Class Imbalance
- Creates synthetic minority class samples
- Balances training set to 1:1 ratio
- Applied **only** to training set (no leakage)
- Improves minority class recall

### Proper Preprocessing Pipeline
- ColumnTransformer for different feature types
- Fit preprocessing only on training data
- Reproducible and production-ready
- Prevents data leakage

---

## 📈 Model Performance Analysis

### Metrics Explanation
| Metric | Meaning | Clinical Value |
|--------|---------|-----------------|
| **Accuracy** | Correct / Total | Overall performance |
| **Precision** | TP / (TP+FP) | False alarm rate |
| **Recall** | TP / (TP+FN) | Miss rate (critical) |
| **F1** | 2×P×R/(P+R) | Balance metric |
| **ROC-AUC** | Area under curve | Best for imbalance |

### ROC Curve Insights
- XGBoost achieves ROC-AUC of 0.8550
- Strong discrimination (>0.8 is considered excellent)
- All tree-based models perform well (RF: 0.8511, GB: 0.8526)
- Gradient boosting methods outperform linear models
- SVM shows lower performance (0.7959) on this dataset

### Feature Importance
- **DNR status** is overwhelmingly important (32.6%) - patients without DNR orders have better survival
- **Cancer status** critical: No cancer (7.9% protective) vs Yes cancer (2.2% risk)
- **Functional status** (ADL scores) indicates patient mobility/self-care ability
- **Disease groups** (CHF, COPD, Lung Cancer, Coma) confirm clinical severity impact
- **Socioeconomic factors** (income, sex, race) show demographic disparities in outcomes

---

## 💡 Production Recommendations

### Short-term Implementation
1. **Deploy XGBoost** - Best ROC-AUC (0.8550), excellent precision/recall balance
2. **Use Probability Scores** - Not hard 0/1 predictions
3. **Set Thresholds** - Different for sensitivity/specificity trade-off
4. **Monitor Performance** - Track drift over time

### Medium-term Improvements
1. **Collect More Features** - Add vital signs, lab trends
2. **Feature Engineering** - Create domain-driven features
3. **Ensemble Methods** - Combine multiple models
4. **Threshold Tuning** - Optimize for clinical context

### Long-term Strategy
1. **External Validation** - Test on new datasets
2. **Fairness Assessment** - Check demographic parity
3. **Causal Analysis** - Understand causation vs correlation
4. **Continuous Learning** - Retrain on new data periodically

---

## ⚠️ Important Notes

### Data Leakage Prevention ✅
- Leakage columns removed before any analysis
- Preprocessing fit only on training set
- SMOTE applied only to training set
- Test set kept completely untouched

### Class Imbalance Handled ✅
- SMOTE creates realistic synthetic samples
- Balanced training set (1:1 ratio)
- Test set kept imbalanced (realistic)
- ROC-AUC used instead of accuracy

### Reproducibility Ensured ✅
- Random seeds set (RANDOM_STATE = 42)
- Stratified cross-validation
- Feature names preserved
- All code documented

---

## 🛠️ Customization Examples

### Change Decision Threshold
```python
# Prioritize sensitivity (catch more deaths)
y_pred_high_recall = (y_pred_proba > 0.4).astype(int)

# Prioritize specificity (fewer false alarms)
y_pred_high_precision = (y_pred_proba > 0.6).astype(int)
```

### Add New Model
```python
from sklearn.ensemble import GradientBoostingClassifier

models['Gradient Boosting'] = {
    'model': GradientBoostingClassifier(random_state=42),
    'params': {'n_estimators': [100], 'max_depth': [5]}
}
```

### Adjust Preprocessing
```python
from sklearn.preprocessing import MinMaxScaler

# Use different scaler
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())  # Changed
])
```

---

## 📊 Generated Visualizations

1. **01_eda_missing_values.png** - EDA: Missing values and target distribution
2. **02_eda_numerical_distributions.png** - Distribution of numerical features
3. **04_confusion_matrices.png** - Confusion matrices for all models
4. **05_roc_curves.png** - ROC curves with AUC scores
5. **06_feature_importance.png** - Top 15 features (Random Forest, XGBoost)
6. **08_shap_summary.png** - SHAP global feature importance
7. **09_shap_waterfall_sample.png** - SHAP explanation for sample instance
8. **10_model_performance_comparison.png** - Comprehensive performance dashboard

---

## 📚 Documentation Files

1. **README.md** (this file) - Overview and quick start
2. **PIPELINE_SUMMARY.md** - Comprehensive technical documentation
3. **QUICK_REFERENCE.md** - Quick lookup guide with FAQs

---

## 🔍 Troubleshooting

### Issue: Different results on rerun
**Solution:** Ensure RANDOM_STATE is set:
```python
import numpy as np
np.random.seed(42)
```

### Issue: Lower than expected performance
**Solution:** Consider:
- Adding more features
- Feature engineering
- Adjusting decision threshold
- Ensemble methods

### Issue: SMOTE not helping
**Solution:** Check:
- Applied only to training set?
- Using correct metrics (ROC-AUC)?
- Sufficient minority samples?

---

## ✨ Conclusion

This pipeline demonstrates **production-ready machine learning** with:
- ✅ Proper handling of data leakage (4 columns removed)
- ✅ Comprehensive preprocessing (31 numerical + 22 categorical features)
- ✅ Multiple model comparison (5 models trained)
- ✅ Rigorous evaluation (5 metrics + cross-validation)
- ✅ Explainability analysis (Feature importance + SHAP)
- ✅ Clean, documented code

**Best Model: XGBoost (ROC-AUC: 0.8550)**
- ✓ 78.86% Accuracy | 84.45% Precision | 84.52% Recall
- ✓ Strong clinical discrimination (>0.8 AUC)
- ✓ DNR status is strongest predictor (32.6% importance)
- ✓ Ready for clinical validation and deployment planning

---

**Version:** 1.1  
**Status:** ✅ Production Ready  
**Last Updated:** 2026-05-05 (Results from latest run)

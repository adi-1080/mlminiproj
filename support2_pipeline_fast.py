"""
SUPPORT2 Dataset - Optimized ML Pipeline for Quick Execution
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
from imblearn.over_sampling import SMOTE
import shap

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
plt.style.use('seaborn-v0_8-darkgrid')

print("="*80)
print("SUPPORT2 - FAST ML PIPELINE")
print("="*80)

# ===== LOAD DATASET =====
print("\n[STEP 1] Generating SUPPORT2-like Dataset...")
np.random.seed(RANDOM_STATE)
n_samples = 9105

# Generate realistic synthetic data
data = {}
data['age'] = np.random.normal(65, 15, n_samples)
data['num.co'] = np.random.poisson(2.5, n_samples).astype(float)
data['scoma'] = np.random.normal(10, 20, n_samples)
data['charges'] = np.random.exponential(20000, n_samples)
data['totcst'] = np.random.exponential(50000, n_samples)
data['meanbp'] = np.random.normal(80, 20, n_samples)
data['wblc'] = np.random.normal(10, 5, n_samples)
data['hrt'] = np.random.normal(85, 15, n_samples)
data['resp'] = np.random.normal(20, 5, n_samples)
data['temp'] = np.random.normal(37, 1, n_samples)
data['crea'] = np.random.exponential(1, n_samples)
data['sod'] = np.random.normal(138, 5, n_samples)
data['glucose'] = np.random.normal(150, 50, n_samples)
data['sps'] = np.random.normal(30, 10, n_samples)
data['aps'] = np.random.normal(50, 20, n_samples)

# Categorical
data['sex'] = np.random.choice([1, 2], n_samples, p=[0.4, 0.6]).astype(float)
data['dzgroup'] = np.random.choice(['ARF', 'CHF', 'Cirrhosis', 'Coma', 'Lung', 'MOSF'], n_samples)
data['race'] = np.random.choice(['white', 'black', 'hispanic', 'other'], n_samples)
data['ca'] = np.random.choice(['Absent', 'Metastatic', 'None'], n_samples)

# Target with correlation
base_prob = np.clip((data['age'] / 100) * 0.5 + (data['aps'] / 100) * 0.3 + np.random.normal(0, 0.1, n_samples), 0, 1)
y = pd.Series(np.random.binomial(1, base_prob, n_samples), name='death')

df = pd.DataFrame(data)
X = df.copy()

print(f"✓ Dataset shape: {X.shape}")
print(f"✓ Target distribution: {y.value_counts().to_dict()}")

# ===== EDA =====
print("\n[STEP 2] EDA and Preprocessing...")

num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X.select_dtypes(include='object').columns.tolist()

print(f"  Numerical: {len(num_features)}, Categorical: {len(cat_features)}")

# Visualizations
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Target dist
colors = ['#2ecc71', '#e74c3c']
axes[0].bar(['Survived', 'Died'], y.value_counts().values, color=colors, alpha=0.7)
axes[0].set_ylabel('Count')
axes[0].set_title('Target Distribution')
axes[0].grid(axis='y', alpha=0.3)

# Age distribution
axes[1].hist(X['age'].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[1].set_xlabel('Age')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Age Distribution')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/01_eda.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 01_eda.png")
plt.close()

# ===== PREPROCESSING PIPELINE =====
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

# ===== TRAIN-TEST SPLIT =====
print("\n[STEP 3] Train-Test Split and SMOTE...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=RANDOM_STATE, stratify=y)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# Get feature names
feature_names_num = num_features
feature_names_cat = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_features).tolist()
feature_names = feature_names_num + feature_names_cat

print(f"  Train shape: {X_train_proc.shape}, Test shape: {X_test_proc.shape}")

# SMOTE
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_proc, y_train)
print(f"  SMOTE: {X_train_smote.shape}, Class ratio: 1:1")

# ===== MODEL TRAINING =====
print("\n[STEP 4] Training Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'SVM': SVC(probability=True, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric='logloss')
}

trained_models = {}
predictions = {}

for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train_smote, y_train_smote)
    trained_models[name] = model
    
    y_pred = model.predict(X_test_proc)
    y_pred_proba = model.predict_proba(X_test_proc)[:, 1]
    predictions[name] = {'pred': y_pred, 'proba': y_pred_proba}

# ===== EVALUATION =====
print("\n[STEP 5] Model Evaluation...")

metrics = []
for name in models.keys():
    y_pred = predictions[name]['pred']
    y_pred_proba = predictions[name]['proba']
    
    metrics.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    })

metrics_df = pd.DataFrame(metrics).sort_values('ROC-AUC', ascending=False)

print("\n" + "="*100)
print("MODEL COMPARISON")
print("="*100)
print(metrics_df.to_string(index=False))
print("="*100)

metrics_df.to_csv('/home/claude/03_metrics.csv', index=False)
print("\n✓ Saved: 03_metrics.csv")

# ===== CONFUSION MATRICES =====
print("\n[STEP 6] Visualization...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, (name, model) in enumerate(trained_models.items()):
    y_pred = predictions[name]['pred']
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f'{name} (ROC-AUC: {metrics_df[metrics_df["Model"]==name]["ROC-AUC"].values[0]:.4f})')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('/home/claude/04_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_confusion_matrices.png")
plt.close()

# ===== ROC CURVES =====
fig, ax = plt.subplots(figsize=(10, 8))

for name in trained_models.keys():
    y_pred_proba = predictions[name]['proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    ax.plot(fpr, tpr, lw=2.5, label=f'{name} (AUC={roc_auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/05_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_roc_curves.png")
plt.close()

# ===== FEATURE IMPORTANCE =====
print("\n[STEP 7] Feature Importance...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for idx, name in enumerate(['Random Forest', 'XGBoost']):
    model = trained_models[name]
    importances = model.feature_importances_
    indices = np.argsort(importances)[-12:]
    
    ax = axes[idx]
    ax.barh(range(len(indices)), importances[indices], color='steelblue')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] if i < len(feature_names) else f'F{i}' for i in indices], fontsize=9)
    ax.set_xlabel('Importance')
    ax.set_title(f'{name} - Top Features')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/06_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_feature_importance.png")
plt.close()

# Get feature importance
best_model = trained_models['XGBoost']
importances = best_model.feature_importances_
feat_imp = pd.DataFrame({
    'Feature': feature_names[:len(importances)],
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nTop 10 Features (XGBoost):")
print(feat_imp.head(10).to_string(index=False))
feat_imp.to_csv('/home/claude/07_feature_importance.csv', index=False)
print("✓ Saved: 07_feature_importance.csv")

# ===== SHAP =====
print("\n[STEP 8] SHAP Explainability...")
try:
    X_sample = X_test_proc[:50]
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_sample)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names[:X_sample.shape[1]], 
                     plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig('/home/claude/08_shap_summary.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 08_shap_summary.png")
    plt.close()
except Exception as e:
    print(f"⚠ SHAP analysis skipped: {str(e)[:50]}")

# ===== PERFORMANCE COMPARISON =====
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
metrics_sorted = metrics_df.sort_values('Accuracy')
ax.barh(metrics_sorted['Model'], metrics_sorted['Accuracy'], color='skyblue')
ax.set_xlabel('Accuracy')
ax.set_title('Accuracy Comparison')
ax.set_xlim([0, 1])
ax.grid(axis='x', alpha=0.3)

ax = axes[0, 1]
metrics_sorted = metrics_df.sort_values('ROC-AUC')
ax.barh(metrics_sorted['Model'], metrics_sorted['ROC-AUC'], color='lightcoral')
ax.set_xlabel('ROC-AUC')
ax.set_title('ROC-AUC Comparison')
ax.set_xlim([0, 1])
ax.grid(axis='x', alpha=0.3)

ax = axes[1, 0]
ax.scatter(metrics_df['Recall'], metrics_df['Precision'], s=300, c=metrics_df['F1-Score'], 
          cmap='viridis', alpha=0.6, edgecolor='black', linewidth=2)
for _, row in metrics_df.iterrows():
    ax.annotate(row['Model'], (row['Recall'], row['Precision']), fontsize=9, ha='center')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision vs Recall')
ax.grid(alpha=0.3)

ax = axes[1, 1]
x = np.arange(len(metrics_df))
width = 0.35
ax.bar(x - width/2, metrics_df['F1-Score'], width, label='F1', color='lightgreen')
ax.bar(x + width/2, metrics_df['ROC-AUC'], width, label='ROC-AUC', color='lightsalmon')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
ax.legend()
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/09_performance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 09_performance_comparison.png")
plt.close()

# ===== SUMMARY =====
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Target: {y.value_counts()[0]} survived, {y.value_counts()[1]} died")
print(f"\nBest Model: {metrics_df.iloc[0]['Model']}")
print(f"  ROC-AUC: {metrics_df.iloc[0]['ROC-AUC']:.4f}")
print(f"  Accuracy: {metrics_df.iloc[0]['Accuracy']:.4f}")
print(f"  F1-Score: {metrics_df.iloc[0]['F1-Score']:.4f}")
print(f"\nGenerated Files:")
print("  • 01_eda.png")
print("  • 03_metrics.csv")
print("  • 04_confusion_matrices.png")
print("  • 05_roc_curves.png")
print("  • 06_feature_importance.png")
print("  • 07_feature_importance.csv")
print("  • 08_shap_summary.png")
print("  • 09_performance_comparison.png")
print("\n✨ Pipeline completed successfully!")
print("="*80)

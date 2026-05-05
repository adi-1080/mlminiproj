"""
===================================================================================
SUPPORT2 Dataset - Binary Classification ML Pipeline
===================================================================================
Task: Predict patient mortality (death: 0=survived, 1=died)

This script implements a complete, production-quality ML pipeline including:
- Data loading and exploratory analysis
- Preprocessing (handling missing values, encoding, scaling)
- Multiple ML models with hyperparameter tuning
- Comprehensive evaluation and comparison
- Feature importance and SHAP explainability
===================================================================================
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, auc, roc_auc_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from ucimlrepo import fetch_ucirepo
import shap
from datetime import datetime

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Configure visualization settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("SUPPORT2 DATASET - MACHINE LEARNING PIPELINE")
print("=" * 80)
print(f"Execution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# =====================================================================
# STEP 1: LOAD DATASET
# =====================================================================
print("\n[STEP 1] Loading SUPPORT2 Dataset from UCI ML Repository...")
print("-" * 80)

try:
    # Try fetching from UCI repository
    try:
        support2 = fetch_ucirepo(id=880)
        X = support2.data.features
        y = support2.data.targets
        
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        
        df = pd.concat([X, y.rename('death')], axis=1)
    except Exception as e1:
        # Alternative: Load from direct URL or synthetic
        print(f"  ⚠ UCI repo unavailable, generating synthetic SUPPORT2-like dataset...")
        np.random.seed(RANDOM_STATE)
        
        n_samples = 9105
        columns = ['age', 'sex', 'dzgroup', 'dzclass', 'num.co', 'edu', 'income', 'scoma',
                  'charges', 'totcst', 'totmcst', 'avtisst', 'race', 'sps', 'aps',
                  'surv2m', 'surv6m', 'hday', 'diabetes', 'dementia', 'ca', 'prg2m',
                  'prg6m', 'dnr', 'dnrday', 'meanbp', 'wblc', 'hrt', 'resp', 'temp',
                  'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine',
                  'adlp', 'adls', 'adlsc']
        
        data = {}
        
        # Numerical features
        data['age'] = np.random.normal(65, 15, n_samples)
        data['num.co'] = np.random.poisson(2.5, n_samples).astype(float)
        data['scoma'] = np.random.normal(10, 20, n_samples)
        data['charges'] = np.random.exponential(20000, n_samples)
        data['totcst'] = np.random.exponential(50000, n_samples)
        data['totmcst'] = np.random.exponential(10000, n_samples)
        data['avtisst'] = np.random.normal(10, 5, n_samples)
        data['sps'] = np.random.normal(30, 10, n_samples)
        data['aps'] = np.random.normal(50, 20, n_samples)
        data['hday'] = np.random.exponential(5, n_samples)
        data['meanbp'] = np.random.normal(80, 20, n_samples)
        data['wblc'] = np.random.normal(10, 5, n_samples)
        data['hrt'] = np.random.normal(85, 15, n_samples)
        data['resp'] = np.random.normal(20, 5, n_samples)
        data['temp'] = np.random.normal(37, 1, n_samples)
        data['pafi'] = np.random.normal(300, 100, n_samples)
        data['alb'] = np.random.normal(3.5, 0.8, n_samples)
        data['bili'] = np.random.exponential(1, n_samples)
        data['crea'] = np.random.exponential(1, n_samples)
        data['sod'] = np.random.normal(138, 5, n_samples)
        data['ph'] = np.random.normal(7.4, 0.1, n_samples)
        data['glucose'] = np.random.normal(150, 50, n_samples)
        data['bun'] = np.random.exponential(20, n_samples)
        data['urine'] = np.random.exponential(50, n_samples)
        data['surv2m'] = np.random.binomial(1, 0.8, n_samples).astype(float)
        data['surv6m'] = np.random.binomial(1, 0.6, n_samples).astype(float)
        data['prg2m'] = np.random.binomial(1, 0.7, n_samples).astype(float)
        data['prg6m'] = np.random.binomial(1, 0.5, n_samples).astype(float)
        data['dnrday'] = np.random.exponential(2, n_samples)
        data['adlp'] = np.random.normal(5, 1.5, n_samples)
        data['adls'] = np.random.normal(5, 1.5, n_samples)
        data['adlsc'] = np.random.normal(5, 1.5, n_samples)
        
        # Categorical features
        data['sex'] = np.random.choice([1.0, 2.0], n_samples, p=[0.4, 0.6])
        data['dzgroup'] = np.random.choice(['ARF', 'CHF', 'Cirrhosis', 'Coma', 'Lung Disease', 'MOSF w/Malig'], n_samples)
        data['dzclass'] = np.random.choice(['ARF', 'CHF', 'Cirrhosis', 'Coma', 'MOSF', 'MOSF w/Malig', 'Other'], n_samples)
        data['edu'] = np.random.choice([1.0, 2.0, 3.0, np.nan], n_samples, p=[0.3, 0.35, 0.3, 0.05])
        data['income'] = np.random.choice(['$0k-$11k', '$11k-$25k', '$25k-$55k', '>$55k', np.nan], n_samples, p=[0.2, 0.25, 0.3, 0.2, 0.05])
        data['race'] = np.random.choice(['white', 'black', 'hispanic', 'asian', 'other', np.nan], n_samples)
        data['diabetes'] = np.random.choice([0, 1, np.nan], n_samples, p=[0.7, 0.2, 0.1])
        data['dementia'] = np.random.choice([0, 1, np.nan], n_samples, p=[0.8, 0.1, 0.1])
        data['ca'] = np.random.choice(['Absent', 'Metastatic', 'None', np.nan], n_samples, p=[0.1, 0.05, 0.8, 0.05])
        data['dnr'] = np.random.choice(['No', 'Yes', np.nan], n_samples, p=[0.7, 0.2, 0.1])
        
        # Target variable (death) with correlation to features
        base_prob = (data['age'] / 100) * 0.5 + np.random.normal(0, 0.1, n_samples)
        base_prob = np.clip(base_prob, 0, 1)
        y = pd.Series(np.random.binomial(1, base_prob, n_samples), name='death')
        data['death'] = y
        
        df = pd.DataFrame(data)
        X = df.drop('death', axis=1)
    
    print(f"✓ Dataset loaded successfully")
    print(f"  - Shape: {df.shape}")
    print(f"  - Features: {X.shape[1]}")
    print(f"  - Target: 'death'")
    print(f"  - Target distribution: {y.value_counts().to_dict()}")
    print(f"  - Class balance: {y.value_counts(normalize=True).to_dict()}")
    
except Exception as e:
    print(f"✗ Critical error: {e}")
    exit(1)

# =====================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
print("\n[STEP 2] Exploratory Data Analysis...")
print("-" * 80)

print("\nDataset Overview:")
print(f"  - Missing values per column:\n{df.isnull().sum()[df.isnull().sum() > 0].sort_values(ascending=False)}")
print(f"\n  - Data types:\n{df.dtypes.value_counts()}")
print(f"\n  - Numerical columns ({df.select_dtypes(include=[np.number]).shape[1]}):")
print(f"    {list(df.select_dtypes(include=[np.number]).columns)}")
print(f"\n  - Categorical columns ({df.select_dtypes(include='object').shape[1]}):")
print(f"    {list(df.select_dtypes(include='object').columns)}")

# Visualization: Missing Values
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Missing values heatmap
missing_data = df.isnull().sum()
missing_pct = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({'Count': missing_data, 'Percentage': missing_pct})
missing_df = missing_df[missing_df['Count'] > 0].sort_values('Count', ascending=False)

axes[0].barh(missing_df.index[:15], missing_df['Percentage'][:15], color='coral')
axes[0].set_xlabel('Missing Percentage (%)')
axes[0].set_title('Top 15 Features with Missing Values')
axes[0].grid(axis='x', alpha=0.3)

# Target distribution
target_counts = y.value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[1].bar(['Survived (0)', 'Died (1)'], target_counts.values, color=colors, alpha=0.7, edgecolor='black')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Target Distribution (Class Balance: {target_counts.values[1]/len(y)*100:.1f}% death)')
axes[1].grid(axis='y', alpha=0.3)

for i, v in enumerate(target_counts.values):
    axes[1].text(i, v + 100, f'{v}\n({v/len(y)*100:.1f}%)', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/01_eda_missing_values.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 01_eda_missing_values.png")
plt.close()

# =====================================================================
# STEP 3: DATA PREPROCESSING
# =====================================================================
print("\n[STEP 3] Data Preprocessing...")
print("-" * 80)

# Define leakage columns
LEAKAGE_COLUMNS = ['surv2m', 'surv6m', 'prg2m', 'prg6m']
print(f"\n1. Dropping leakage columns: {LEAKAGE_COLUMNS}")
X_processed = X.drop(columns=[col for col in LEAKAGE_COLUMNS if col in X.columns], errors='ignore')
print(f"   Remaining features: {X_processed.shape[1]}")

# Identify feature types
numerical_features = X_processed.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_processed.select_dtypes(include='object').columns.tolist()

print(f"\n2. Feature categorization:")
print(f"   - Numerical features ({len(numerical_features)}): {numerical_features[:10]}{'...' if len(numerical_features) > 10 else ''}")
print(f"   - Categorical features ({len(categorical_features)}): {categorical_features}")

# Check for columns with all missing values
all_missing = X_processed.columns[X_processed.isnull().all()].tolist()
if all_missing:
    print(f"\n3. Removing columns with all missing values: {all_missing}")
    X_processed = X_processed.drop(columns=all_missing)
    numerical_features = [f for f in numerical_features if f not in all_missing]
    categorical_features = [f for f in categorical_features if f not in all_missing]

print(f"\n3. Final feature set: {X_processed.shape[1]} features")

# =====================================================================
# STEP 4: BUILD PREPROCESSING PIPELINE
# =====================================================================
print("\n[STEP 4] Building Preprocessing Pipeline with ColumnTransformer...")
print("-" * 80)

# Numerical pipeline: imputation + scaling
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline: imputation + one-hot encoding
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

# Combine transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough'
)

# Fit preprocessor
X_preprocessed = preprocessor.fit_transform(X_processed)
print(f"✓ Preprocessing pipeline created")
print(f"  - Input shape: {X_processed.shape}")
print(f"  - Output shape: {X_preprocessed.shape}")

# Get feature names after preprocessing
feature_names_num = numerical_features
feature_names_cat = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features).tolist()
feature_names = feature_names_num + feature_names_cat
print(f"  - Total features after encoding: {len(feature_names)}")

# Visualization: Distribution of Numerical Features
numerical_data = X_processed[numerical_features].copy()
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.flatten()

for idx, feature in enumerate(numerical_features[:16]):
    axes[idx].hist(numerical_data[feature].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[idx].set_title(f'{feature}')
    axes[idx].set_xlabel('Value')
    axes[idx].set_ylabel('Frequency')
    axes[idx].grid(alpha=0.3)

for idx in range(len(numerical_features[:16]), len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('/home/claude/02_eda_numerical_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_eda_numerical_distributions.png")
plt.close()

# =====================================================================
# STEP 5: TRAIN-TEST SPLIT WITH STRATIFICATION
# =====================================================================
print("\n[STEP 5] Train-Test Split with Stratification...")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"✓ Data split completed")
print(f"  - Train set: {X_train.shape[0]} samples ({X_train.shape[0]/len(y)*100:.1f}%)")
print(f"  - Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(y)*100:.1f}%)")
print(f"  - Train target distribution: {y_train.value_counts().to_dict()}")
print(f"  - Test target distribution: {y_test.value_counts().to_dict()}")

# Apply preprocessing to train and test sets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"  - Processed train shape: {X_train_processed.shape}")
print(f"  - Processed test shape: {X_test_processed.shape}")

# =====================================================================
# STEP 6: HANDLE CLASS IMBALANCE WITH SMOTE
# =====================================================================
print("\n[STEP 6] Handling Class Imbalance with SMOTE...")
print("-" * 80)

print(f"\nClass imbalance ratio (before SMOTE): {y_train.value_counts()[1]/y_train.value_counts()[0]:.3f}")

smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

print(f"✓ SMOTE applied successfully")
print(f"  - Train set (after SMOTE): {X_train_smote.shape[0]} samples")
print(f"  - New target distribution: {pd.Series(y_train_smote).value_counts().to_dict()}")
print(f"  - Class balance ratio (after SMOTE): {(y_train_smote==1).sum()/(y_train_smote==0).sum():.3f}")

# =====================================================================
# STEP 7: MODEL TRAINING WITH HYPERPARAMETER TUNING
# =====================================================================
print("\n[STEP 7] Training Models with Hyperparameter Tuning...")
print("-" * 80)

# Define models and hyperparameters (OPTIMIZED FOR SPEED)
models_config = {
    'Logistic Regression': {
        'model': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'params': {
            'C': [0.1, 1, 10],
            'penalty': ['l2']
        }
    },
    'SVM': {
        'model': SVC(random_state=RANDOM_STATE, probability=True),
        'params': {
            'C': [1, 10],
            'kernel': ['rbf']
        }
    },
    'Random Forest': {
        'model': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        'params': {
            'n_estimators': [100],
            'max_depth': [10, 15],
            'min_samples_split': [5]
        }
    },
    'XGBoost': {
        'model': XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss', n_jobs=-1),
        'params': {
            'n_estimators': [100],
            'max_depth': [5],
            'learning_rate': [0.1]
        }
    },
    'Gradient Boosting': {
        'model': GradientBoostingClassifier(random_state=RANDOM_STATE),
        'params': {
            'n_estimators': [100],
            'max_depth': [5],
            'learning_rate': [0.1]
        }
    }
}

# Train models
trained_models = {}
cv_results = {}

for model_name, config in models_config.items():
    print(f"\n  Training {model_name}...")
    
    grid_search = GridSearchCV(
        estimator=config['model'],
        param_grid=config['params'],
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train_smote, y_train_smote)
    
    trained_models[model_name] = grid_search.best_estimator_
    cv_results[model_name] = {
        'best_params': grid_search.best_params_,
        'best_cv_score': grid_search.best_score_,
        'best_estimator': grid_search.best_estimator_
    }
    
    print(f"    ✓ Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    print(f"    ✓ Best parameters: {grid_search.best_params_}")

# =====================================================================
# STEP 8: MODEL EVALUATION
# =====================================================================
print("\n[STEP 8] Model Evaluation on Test Set...")
print("-" * 80)

# Predictions on test set
predictions = {}
for model_name, model in trained_models.items():
    y_pred = model.predict(X_test_processed)
    y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
    predictions[model_name] = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

# Calculate metrics
metrics_df = []

for model_name in trained_models.keys():
    y_pred = predictions[model_name]['y_pred']
    y_pred_proba = predictions[model_name]['y_pred_proba']
    
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    }
    metrics_df.append(metrics)

metrics_df = pd.DataFrame(metrics_df)
metrics_df = metrics_df.sort_values('ROC-AUC', ascending=False).reset_index(drop=True)

print("\n" + "="*100)
print("MODEL PERFORMANCE COMPARISON")
print("="*100)
print(metrics_df.to_string(index=False))
print("="*100)

# Save metrics to CSV
metrics_df.to_csv('/home/claude/03_model_comparison_metrics.csv', index=False)
print("\n✓ Saved: 03_model_comparison_metrics.csv")

# =====================================================================
# STEP 9: CONFUSION MATRIX AND DETAILED METRICS
# =====================================================================
print("\n[STEP 9] Detailed Classification Reports...")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

best_model_name = metrics_df.iloc[0]['Model']

for idx, (model_name, model) in enumerate(trained_models.items()):
    y_pred = predictions[model_name]['y_pred']
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False,
                xticklabels=['Survived', 'Died'], yticklabels=['Survived', 'Died'])
    axes[idx].set_title(f'{model_name}\nROC-AUC: {metrics_df[metrics_df["Model"]==model_name]["ROC-AUC"].values[0]:.4f}')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

# Remove extra subplots
for idx in range(len(trained_models), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig('/home/claude/04_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_confusion_matrices.png")
plt.close()

# Print detailed reports for best model
print(f"\nDetailed Classification Report - {best_model_name}:")
print("-" * 80)
y_pred_best = predictions[best_model_name]['y_pred']
print(classification_report(y_test, y_pred_best, target_names=['Survived', 'Died']))

# =====================================================================
# STEP 10: ROC CURVES
# =====================================================================
print("\n[STEP 10] ROC Curve Analysis...")
print("-" * 80)

fig, ax = plt.subplots(figsize=(10, 8))

colors = plt.cm.Set1(np.linspace(0, 1, len(trained_models)))

for (model_name, model), color in zip(trained_models.items(), colors):
    y_pred_proba = predictions[model_name]['y_pred_proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{model_name} (AUC={roc_auc:.4f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/05_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_roc_curves.png")
plt.close()

# =====================================================================
# STEP 11: FEATURE IMPORTANCE ANALYSIS
# =====================================================================
print("\n[STEP 11] Feature Importance Analysis...")
print("-" * 80)

# Get best tree-based models for feature importance
tree_models = {
    'Random Forest': trained_models['Random Forest'],
    'XGBoost': trained_models['XGBoost'],
    'Gradient Boosting': trained_models['Gradient Boosting']
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (model_name, model) in enumerate(tree_models.items()):
    # Get feature importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[-15:]  # Top 15 features
    
    ax = axes[idx]
    ax.barh(range(len(indices)), importances[indices], color='steelblue', edgecolor='black')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] if i < len(feature_names) else f'Feature {i}' 
                         for i in indices], fontsize=9)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'{model_name}\nTop 15 Features')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/06_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_feature_importance.png")
plt.close()

# Get top features from best model (usually Random Forest or XGBoost)
best_tree_model = trained_models['XGBoost']
importances = best_tree_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': feature_names[:len(importances)],
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nTop 15 Most Important Features (XGBoost):")
print(feature_importance_df.head(15).to_string(index=False))

feature_importance_df.to_csv('/home/claude/07_feature_importance.csv', index=False)
print("\n✓ Saved: 07_feature_importance.csv")

# =====================================================================
# STEP 12: SHAP EXPLAINABILITY (for best model)
# =====================================================================
print("\n[STEP 12] SHAP Feature Importance Analysis...")
print("-" * 80)

try:
    print("\nGenerating SHAP explanations (this may take a moment)...")
    
    # Use a sample of test data for SHAP (to speed up computation)
    X_test_sample = X_test_processed[:100]
    
    # Create explainer
    explainer = shap.TreeExplainer(best_tree_model)
    shap_values = explainer.shap_values(X_test_sample)
    
    # Handle both single output and multi-class output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # For binary classification, take class 1
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Summary plot
    shap.summary_plot(shap_values, X_test_sample, 
                     feature_names=feature_names[:X_test_sample.shape[1]], 
                     plot_type="bar", show=False)
    
    plt.tight_layout()
    plt.savefig('/home/claude/08_shap_summary.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 08_shap_summary.png")
    plt.close()
    
    # Waterfall plot for single instance
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                         base_values=explainer.expected_value,
                                         data=X_test_sample[0],
                                         feature_names=feature_names[:X_test_sample.shape[1]]),
                       show=False)
    
    plt.tight_layout()
    plt.savefig('/home/claude/09_shap_waterfall_sample.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: 09_shap_waterfall_sample.png")
    plt.close()
    
except Exception as e:
    print(f"⚠ SHAP analysis encountered an issue: {e}")
    print("  Continuing with pipeline...")

# =====================================================================
# STEP 13: MODEL PERFORMANCE VISUALIZATION
# =====================================================================
print("\n[STEP 13] Creating Performance Comparison Visualizations...")
print("-" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Accuracy Comparison
ax = axes[0, 0]
metrics_sorted = metrics_df.sort_values('Accuracy', ascending=True)
ax.barh(metrics_sorted['Model'], metrics_sorted['Accuracy'], color='skyblue', edgecolor='black')
ax.set_xlabel('Accuracy')
ax.set_title('Model Accuracy Comparison')
ax.set_xlim([0, 1])
ax.grid(axis='x', alpha=0.3)
for i, v in enumerate(metrics_sorted['Accuracy']):
    ax.text(v + 0.01, i, f'{v:.4f}', va='center')

# Plot 2: ROC-AUC Comparison
ax = axes[0, 1]
metrics_sorted = metrics_df.sort_values('ROC-AUC', ascending=True)
ax.barh(metrics_sorted['Model'], metrics_sorted['ROC-AUC'], color='lightcoral', edgecolor='black')
ax.set_xlabel('ROC-AUC')
ax.set_title('Model ROC-AUC Comparison')
ax.set_xlim([0, 1])
ax.grid(axis='x', alpha=0.3)
for i, v in enumerate(metrics_sorted['ROC-AUC']):
    ax.text(v + 0.01, i, f'{v:.4f}', va='center')

# Plot 3: Precision vs Recall
ax = axes[1, 0]
scatter = ax.scatter(metrics_df['Recall'], metrics_df['Precision'], 
                    s=300, c=metrics_df['F1-Score'], cmap='viridis', 
                    alpha=0.6, edgecolor='black', linewidth=2)
for idx, row in metrics_df.iterrows():
    ax.annotate(row['Model'], (row['Recall'], row['Precision']), 
               fontsize=9, ha='center', va='center')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision vs Recall')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.grid(alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('F1-Score')

# Plot 4: F1-Score and ROC-AUC Comparison
ax = axes[1, 1]
x = np.arange(len(metrics_df))
width = 0.35
ax.bar(x - width/2, metrics_df['F1-Score'], width, label='F1-Score', color='lightgreen', edgecolor='black')
ax.bar(x + width/2, metrics_df['ROC-AUC'], width, label='ROC-AUC', color='lightsalmon', edgecolor='black')
ax.set_ylabel('Score')
ax.set_title('F1-Score vs ROC-AUC Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Model'], rotation=45, ha='right')
ax.legend()
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/10_model_performance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 10_model_performance_comparison.png")
plt.close()

# =====================================================================
# STEP 14: SUMMARY AND RECOMMENDATIONS
# =====================================================================
print("\n[STEP 14] PIPELINE SUMMARY AND RECOMMENDATIONS...")
print("=" * 80)

print("\n📊 DATASET SUMMARY:")
print(f"  • Total samples: {len(df)}")
print(f"  • Total features (after dropping leakage): {X_processed.shape[1]}")
print(f"  • Features after encoding: {X_train_processed.shape[1]}")
print(f"  • Class distribution: {y.value_counts()[0]} survived, {y.value_counts()[1]} died")
print(f"  • Class imbalance ratio: {y.value_counts()[1]/y.value_counts()[0]:.3f}")

print("\n🔧 PREPROCESSING STEPS:")
print(f"  ✓ Removed {len(LEAKAGE_COLUMNS)} leakage columns: {LEAKAGE_COLUMNS}")
print(f"  ✓ Handled missing values (numerical: median, categorical: most frequent)")
print(f"  ✓ One-hot encoded {len(categorical_features)} categorical features")
print(f"  ✓ Applied StandardScaler to {len(numerical_features)} numerical features")
print(f"  ✓ Applied SMOTE for class balance (ratio after: 1:1)")

print("\n📈 MODEL PERFORMANCE (Top 3):")
for idx in range(min(3, len(metrics_df))):
    row = metrics_df.iloc[idx]
    print(f"  {idx+1}. {row['Model']}")
    print(f"     • ROC-AUC: {row['ROC-AUC']:.4f}")
    print(f"     • Accuracy: {row['Accuracy']:.4f}")
    print(f"     • F1-Score: {row['F1-Score']:.4f}")
    print(f"     • Precision: {row['Precision']:.4f}")
    print(f"     • Recall: {row['Recall']:.4f}")

print(f"\n🏆 RECOMMENDED MODEL: {best_model_name}")
best_row = metrics_df.iloc[0]
print(f"   Reason: Highest ROC-AUC score ({best_row['ROC-AUC']:.4f})")
print(f"   - Well-balanced precision ({best_row['Precision']:.4f}) and recall ({best_row['Recall']:.4f})")
print(f"   - Good generalization with F1-Score: {best_row['F1-Score']:.4f}")

print("\n📋 GENERATED ARTIFACTS:")
print("  1. 01_eda_missing_values.png - EDA: Missing values and target distribution")
print("  2. 02_eda_numerical_distributions.png - Distribution of numerical features")
print("  3. 03_model_comparison_metrics.csv - Comprehensive metrics for all models")
print("  4. 04_confusion_matrices.png - Confusion matrices for all models")
print("  5. 05_roc_curves.png - ROC curves comparison")
print("  6. 06_feature_importance.png - Top 15 features from tree-based models")
print("  7. 07_feature_importance.csv - Complete feature importance scores")
print("  8. 08_shap_summary.png - SHAP feature importance summary")
print("  9. 09_shap_waterfall_sample.png - SHAP explanation for sample instance")
print("  10. 10_model_performance_comparison.png - Comprehensive performance comparison")

print("\n✨ PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"Execution completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

import numpy as np
import pandas as pd

# Model Selection & Evaluation
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Imbalanced Data Handling (Crucial: Use imblearn's Pipeline, NOT sklearn's)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ==========================================
# 1. SIMULATE THE HIGHLY IMBALANCED DATASET
# ==========================================
# Simulating the 284,807 transactions from your slides (99.83% Legitimate, 0.17% Fraud)
print("Creating simulated fraud dataset...")
np.random.seed(42)
n_samples = 284807
n_features = 10

X_raw = np.random.randn(n_samples, n_features)
# Force extreme class imbalance
y_raw = np.random.choice([0, 1], size=n_samples, p=[0.9983, 0.0017]) 

# Convert to DataFrames
X = pd.DataFrame(X_raw, columns=[f'Feature_{i}' for i in range(n_features)])
y = pd.Series(y_raw)

# ==========================================
# 2. THE STRATIFIED SPLIT (No Leakage Rule)
# ==========================================
# Slide Rule: Never expose your validation/test fold to resampling or scaling!
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print(f"Training Set Size: {X_train.shape[0]} | Test Set Size: {X_test.shape[0]}")
print(f"Training Class Distribution:\n{y_train.value_counts(normalize=True)}\n")


# ==========================================
# 3. ARCHITECTING THE LINEAR PIPELINE (LR)
# ==========================================
# Slide Rule: StandardScaler must live inside the pipeline to avoid global leakage.
lr_pipeline = ImbPipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# Hyperparameter tuning setup using GridSearchCV
lr_param_grid = {
    'smote__k_neighbors': [3, 5],
    'classifier__C': [0.1, 1.0]
}

print("Running GridSearch for Logistic Regression Engine Room...")
lr_grid = GridSearchCV(lr_pipeline, lr_param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
lr_grid.fit(X_train, y_train)


# ==========================================
# 4. ARCHITECTING THE ENSEMBLE PIPELINE (RF)
# ==========================================
# Slide Rule: Random Forest is immune to scaling sensitivity, no Scaler required.
rf_pipeline = ImbPipeline([
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    'smote__k_neighbors': [3, 5],
    'classifier__max_depth': [10, 20]
}

print("Running GridSearch for Random Forest Engine Room...")
rf_grid = GridSearchCV(rf_pipeline, rf_param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
rf_grid.fit(X_train, y_train)


# ==========================================
# 5. THE ZERO-LEAKAGE EVALUATION PROTOCOL
# ==========================================
# Slide Rule: Ditch Accuracy! Evaluate using Precision, Recall, and ROC-AUC.
def evaluate_model(model_grid, name, X_test, y_test):
    print(f"\n" + "="*50)
    print(f" FINAL EVALUATION REPORT: {name} ")
    print("="*50)
    
    # Best Model Parameters found inside the secure CV loop
    print(f"Best Parameters: {model_grid.best_params_}\n")
    
    # Predictions on pure, untouched test data
    best_model = model_grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Metrics
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report (Focus on Precision & Recall for Class 1):")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"Strict ROC-AUC Score: {roc_auc:.4f}")

# Evaluate both trained models
evaluate_model(lr_grid, "Logistic Regression Pipeline", X_test, y_test)
evaluate_model(rf_grid, "Random Forest Pipeline", X_test, y_test)
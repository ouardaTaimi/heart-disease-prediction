"""
HEART DISEASE PREDICTION - TRAINING SCRIPT (SAVE MODEL VERSION)
This is your original training script modified to save the model and scaler
for use by the PHP web application.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# ============================================================
# LOAD AND PREPROCESS DATA
# ============================================================

df = pd.read_csv("heart.csv")
df_clean = df.copy()

# Fix zero cholesterol values
zero_chol = (df_clean["Cholesterol"] == 0).sum()
median_chol = df_clean[df_clean["Cholesterol"] != 0]["Cholesterol"].median()
df_clean["Cholesterol"] = df_clean["Cholesterol"].replace(0, median_chol)

# Encode categorical columns
cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
le = LabelEncoder()
for col in cat_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

# Split features and target
X = df_clean.drop("HeartDisease", axis=1)
y = df_clean["HeartDisease"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# ============================================================
# TRAIN RANDOM FOREST WITH HYPERPARAMETER TUNING
# ============================================================

print("Training Random Forest with GridSearchCV...")

param_grid = {
    "n_estimators"      : [100, 200, 300],
    "max_depth"         : [None, 5, 10, 15],
    "min_samples_split" : [2, 5, 10],
    "max_features"      : ["sqrt", "log2"],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(X_train_sc, y_train)

best_rf = grid_search.best_estimator_

# Evaluate
y_pred = best_rf.predict(X_test_sc)
y_proba = best_rf.predict_proba(X_test_sc)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test AUC-ROC: {auc:.4f}")

# ============================================================
# SAVE MODEL AND SCALER
# ============================================================

print("\nSaving model and scaler...")

# Save the trained model
with open('model.pkl', 'wb') as f:
    pickle.dump(best_rf, f)
print("✅ Model saved as model.pkl")

# Save the fitted scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Scaler saved as scaler.pkl")

print("\n" + "="*60)
print("MODEL READY FOR DEPLOYMENT")
print("="*60)
print("Your trained model is ready to use with the PHP app.")
print("Ensure model.pkl and scaler.pkl are in the same directory")
print("as index.php and predict.py")
# ============================================================
#  HEART DISEASE PREDICTION PROJECT
#  Dataset: fedesoriano - Heart Failure Prediction (Kaggle)
#  Module: AI & Big Data
# ============================================================
# Dataset link: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
# Download heart.csv from that link and place it in the same folder as this script.


# ============================================================
# STEP 0 — INSTALL REQUIRED LIBRARIES (run once in terminal)
# ============================================================
# pip install pandas numpy matplotlib seaborn scikit-learn xgboost


# ============================================================
# STEP 1 — IMPORT LIBRARIES
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

print("✅ Libraries imported successfully.\n")


# ============================================================
# STEP 2 — LOAD THE DATASET
# ============================================================
"""
DATASET DESCRIPTION
-------------------
918 patient records | 11 features + 1 target variable

Features:
  Age            : Patient age in years
  Sex            : M (Male) / F (Female)
  ChestPainType  : TA (Typical Angina), ATA (Atypical Angina),
                   NAP (Non-Anginal Pain), ASY (Asymptomatic)
  RestingBP      : Resting blood pressure (mm Hg)
  Cholesterol    : Serum cholesterol (mm/dl)
  FastingBS      : Fasting blood sugar > 120 mg/dl → 1, else 0
  RestingECG     : Normal / ST / LVH
  MaxHR          : Maximum heart rate achieved (60–202)
  ExerciseAngina : Exercise-induced angina → Y / N
  Oldpeak        : ST depression value (numeric)
  ST_Slope       : Up / Flat / Down

Target:
  HeartDisease   : 1 = Heart Disease, 0 = Normal
"""

df = pd.read_csv("heart.csv")

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)


# ============================================================
# STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# ----- 3.1 Basic Statistics -----
print("\n--- Basic Statistics ---")
print(df.describe())

# ----- 3.2 Check for missing values -----
print("\n--- Missing Values ---")
print(df.isnull().sum())
# This dataset has 0 null values — no imputation needed.

# ----- 3.3 Target variable distribution -----
print("\n--- Target Distribution ---")
print(df["HeartDisease"].value_counts())
print(f"Heart Disease %: {df['HeartDisease'].mean()*100:.1f}%")

# ----- 3.4 Visualizations -----
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("EDA — Heart Disease Prediction Dataset", fontsize=16, fontweight="bold")

# Plot 1: Target balance
df["HeartDisease"].value_counts().plot(
    kind="bar", ax=axes[0, 0], color=["#2ecc71", "#e74c3c"], edgecolor="black"
)
axes[0, 0].set_title("Target: Heart Disease (0=Normal, 1=Disease)")
axes[0, 0].set_xlabel("")
axes[0, 0].set_xticklabels(["Normal (0)", "Disease (1)"], rotation=0)

# Plot 2: Age distribution by class
df[df["HeartDisease"] == 0]["Age"].plot(
    kind="hist", bins=20, alpha=0.6, ax=axes[0, 1], color="#2ecc71", label="Normal"
)
df[df["HeartDisease"] == 1]["Age"].plot(
    kind="hist", bins=20, alpha=0.6, ax=axes[0, 1], color="#e74c3c", label="Disease"
)
axes[0, 1].set_title("Age Distribution by Class")
axes[0, 1].legend()

# Plot 3: Chest Pain Type
ct = df.groupby(["ChestPainType", "HeartDisease"]).size().unstack()
ct.plot(kind="bar", ax=axes[0, 2], color=["#2ecc71", "#e74c3c"], edgecolor="black")
axes[0, 2].set_title("Chest Pain Type vs Heart Disease")
axes[0, 2].set_xticklabels(axes[0, 2].get_xticklabels(), rotation=15)
axes[0, 2].legend(["Normal", "Disease"])

# Plot 4: MaxHR boxplot
df.boxplot(column="MaxHR", by="HeartDisease", ax=axes[1, 0],
           patch_artist=True)
axes[1, 0].set_title("Max Heart Rate vs Heart Disease")
axes[1, 0].set_xlabel("HeartDisease (0=Normal, 1=Disease)")
plt.sca(axes[1, 0])
plt.title("Max Heart Rate vs Heart Disease")

# Plot 5: Sex distribution
sex_dist = df.groupby(["Sex", "HeartDisease"]).size().unstack()
sex_dist.plot(kind="bar", ax=axes[1, 1], color=["#2ecc71", "#e74c3c"], edgecolor="black")
axes[1, 1].set_title("Sex vs Heart Disease")
axes[1, 1].set_xticklabels(["Female", "Male"], rotation=0)
axes[1, 1].legend(["Normal", "Disease"])

# Plot 6: Cholesterol distribution
df[df["HeartDisease"] == 0]["Cholesterol"].plot(
    kind="hist", bins=25, alpha=0.6, ax=axes[1, 2], color="#2ecc71", label="Normal"
)
df[df["HeartDisease"] == 1]["Cholesterol"].plot(
    kind="hist", bins=25, alpha=0.6, ax=axes[1, 2], color="#e74c3c", label="Disease"
)
axes[1, 2].set_title("Cholesterol Distribution by Class")
axes[1, 2].legend()

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ EDA plots saved as eda_plots.png")

# ----- 3.5 Correlation Heatmap (numeric only) -----
plt.figure(figsize=(10, 7))
numeric_cols = df.select_dtypes(include=np.number)
sns.heatmap(numeric_cols.corr(), annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, linewidths=0.5)
plt.title("Correlation Matrix — Numeric Features", fontsize=14)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Correlation heatmap saved as correlation_heatmap.png")


# ============================================================
# STEP 4 — DATA PREPROCESSING
# ============================================================

"""
PREPROCESSING STEPS:
  1. Fix zero values in Cholesterol (biologically impossible → replace with median)
  2. Encode categorical variables with LabelEncoder
  3. Scale numerical features with StandardScaler
"""

df_clean = df.copy()

# ----- 4.1 Fix biologically impossible zero cholesterol values -----
zero_chol = (df_clean["Cholesterol"] == 0).sum()
print(f"\nRows with Cholesterol = 0: {zero_chol}")
median_chol = df_clean[df_clean["Cholesterol"] != 0]["Cholesterol"].median()
df_clean["Cholesterol"] = df_clean["Cholesterol"].replace(0, median_chol)
print(f"Replaced 0-cholesterol with median: {median_chol}")

# ----- 4.2 Encode categorical columns -----
cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
le = LabelEncoder()
for col in cat_cols:
    df_clean[col] = le.fit_transform(df_clean[col])
    print(f"  Encoded '{col}' → {df_clean[col].unique()}")

print("\nDataset after encoding:")
print(df_clean.head(3))

# ----- 4.3 Define Features (X) and Target (y) -----
X = df_clean.drop("HeartDisease", axis=1)
y = df_clean["HeartDisease"]
print(f"\nFeatures shape: {X.shape}")
print(f"Target shape  : {y.shape}")

# ----- 4.4 Train / Test Split (80% train, 20% test) -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]} samples")
print(f"Test  size: {X_test.shape[0]} samples")

# ----- 4.5 Feature Scaling -----
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit on train only
X_test_sc  = scaler.transform(X_test)        # apply same scale to test

print("\n✅ Preprocessing complete.")


# ============================================================
# STEP 5 — TRAIN MULTIPLE MODELS & COMPARE
# ============================================================
"""
We train 7 classifiers and compare their performance:
  1. Logistic Regression    → linear baseline
  2. Decision Tree          → interpretable tree
  3. Random Forest          → bagging ensemble
  4. Gradient Boosting      → boosting ensemble
  5. XGBoost                → optimised boosting
  6. SVM                    → max-margin classifier
  7. K-Nearest Neighbors    → distance-based
"""

models = {
    "Logistic Regression"  : LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"        : DecisionTreeClassifier(random_state=42),
    "Random Forest"        : RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting"    : GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost"              : XGBClassifier(n_estimators=100, use_label_encoder=False,
                                           eval_metric="logloss", random_state=42),
    "SVM"                  : SVC(kernel="rbf", probability=True, random_state=42),
    "KNN"                  : KNeighborsClassifier(n_neighbors=5),
}

results = []

print("\n" + "="*65)
print(f"{'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10} {'CV Mean':>10}")
print("="*65)

for name, model in models.items():
    # Train
    model.fit(X_train_sc, y_train)
    # Predict
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    # 5-fold cross-validation on TRAINING set
    cv  = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy").mean()

    results.append({"Model": name, "Accuracy": acc, "AUC-ROC": auc, "CV Mean": cv})
    print(f"{name:<25} {acc:>10.4f} {auc:>10.4f} {cv:>10.4f}")

print("="*65)

results_df = pd.DataFrame(results).sort_values("AUC-ROC", ascending=False)
print("\nRanked by AUC-ROC:")
print(results_df.to_string(index=False))

# ----- Comparison Bar Chart -----
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(results_df))
width = 0.28
ax.bar(x - width, results_df["Accuracy"], width, label="Accuracy", color="#3498db")
ax.bar(x,         results_df["AUC-ROC"],  width, label="AUC-ROC",  color="#e74c3c")
ax.bar(x + width, results_df["CV Mean"],  width, label="CV Mean",  color="#2ecc71")
ax.set_xticks(x)
ax.set_xticklabels(results_df["Model"], rotation=20, ha="right")
ax.set_ylim(0.7, 1.0)
ax.set_title("Model Comparison: Accuracy, AUC-ROC, CV Score", fontsize=13)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Model comparison chart saved as model_comparison.png")


# ============================================================
# STEP 6 — BEST MODEL: RANDOM FOREST HYPERPARAMETER TUNING
# ============================================================
"""
We use GridSearchCV to find the optimal hyperparameters for
Random Forest (typically the top performer on this dataset).
"""

print("\n--- Hyperparameter Tuning: Random Forest ---")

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

print(f"\nBest Parameters : {grid_search.best_params_}")
print(f"Best CV AUC-ROC : {grid_search.best_score_:.4f}")

best_rf = grid_search.best_estimator_
y_pred_best  = best_rf.predict(X_test_sc)
y_proba_best = best_rf.predict_proba(X_test_sc)[:, 1]

print(f"\nTuned Random Forest — Test Accuracy : {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Tuned Random Forest — Test AUC-ROC  : {roc_auc_score(y_test, y_proba_best):.4f}")


# ============================================================
# STEP 7 — DETAILED EVALUATION OF BEST MODEL
# ============================================================

# ----- 7.1 Classification Report -----
print("\n--- Classification Report (Tuned Random Forest) ---")
print(classification_report(y_test, y_pred_best, target_names=["Normal", "Heart Disease"]))

# ----- 7.2 Confusion Matrix -----
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Disease"],
            yticklabels=["Normal", "Disease"])
plt.title("Confusion Matrix — Tuned Random Forest", fontsize=13)
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Confusion matrix saved as confusion_matrix.png")

"""
CONFUSION MATRIX READING:
  True Positive  (TP): Correctly predicted Heart Disease
  True Negative  (TN): Correctly predicted Normal
  False Positive (FP): Normal patient predicted as Disease  (Type I error)
  False Negative (FN): Disease patient predicted as Normal  (Type II error - DANGEROUS!)

Precision = TP / (TP + FP)   → Of all "Disease" predictions, how many were correct?
Recall    = TP / (TP + FN)   → Of all actual Disease cases, how many did we catch?
F1 Score  = 2 * P * R / (P + R) → Harmonic mean of Precision & Recall
"""

# ----- 7.3 ROC Curve -----
fpr, tpr, thresholds = roc_curve(y_test, y_proba_best)
auc_score = roc_auc_score(y_test, y_proba_best)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC Curve (AUC = {auc_score:.4f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve — Tuned Random Forest", fontsize=13)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ ROC curve saved as roc_curve.png")

"""
ROC CURVE EXPLANATION:
  - X-axis: False Positive Rate = FP / (FP + TN)
  - Y-axis: True Positive Rate (Recall) = TP / (TP + FN)
  - AUC (Area Under Curve): ranges 0 to 1
      * 0.5 → random model (useless)
      * 0.7–0.8 → acceptable
      * 0.8–0.9 → good
      * > 0.9  → excellent
"""


# ============================================================
# STEP 8 — FEATURE IMPORTANCE
# ============================================================
"""
Feature importance tells us WHICH features the Random Forest
considers most useful for making predictions.
Higher bar = more important feature.
"""

importances = pd.Series(best_rf.feature_importances_, index=X.columns)
importances_sorted = importances.sort_values(ascending=False)

plt.figure(figsize=(10, 5))
importances_sorted.plot(kind="bar", color="#3498db", edgecolor="black")
plt.title("Feature Importance — Tuned Random Forest", fontsize=13)
plt.ylabel("Importance Score")
plt.xlabel("Features")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Feature importance plot saved as feature_importance.png")

print("\nTop 5 most important features:")
print(importances_sorted.head(5).to_string())


# ============================================================
# STEP 9 — ROC CURVES FOR ALL MODELS (comparison)
# ============================================================

plt.figure(figsize=(10, 7))

for name, model in models.items():
    y_p = model.predict_proba(X_test_sc)[:, 1]
    fpr_m, tpr_m, _ = roc_curve(y_test, y_p)
    auc_m = roc_auc_score(y_test, y_p)
    plt.plot(fpr_m, tpr_m, lw=1.5, label=f"{name} (AUC={auc_m:.3f})")

# Add tuned RF
fpr_t, tpr_t, _ = roc_curve(y_test, y_proba_best)
auc_t = roc_auc_score(y_test, y_proba_best)
plt.plot(fpr_t, tpr_t, lw=2.5, linestyle="--", color="black",
         label=f"Tuned RF (AUC={auc_t:.3f})")

plt.plot([0, 1], [0, 1], color="lightgray", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — All Models", fontsize=13)
plt.legend(loc="lower right", fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_all_models.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ All models ROC curve saved as roc_all_models.png")


# ============================================================
# STEP 10 — PREDICT ON A NEW PATIENT (DEMO)
# ============================================================
"""
Let's demonstrate how the model works on a new patient record.
We create a fake patient and ask the model to predict.
"""

print("\n--- Demo: Predicting for a New Patient ---")

# Encoding reference (from LabelEncoder on original df):
#   Sex:            F=0, M=1
#   ChestPainType:  ASY=0, ATA=1, NAP=2, TA=3
#   RestingECG:     LVH=0, Normal=1, ST=2
#   ExerciseAngina: N=0, Y=1
#   ST_Slope:       Down=0, Flat=1, Up=2

new_patient = pd.DataFrame({
    "Age"           : [55],
    "Sex"           : [1],        # Male
    "ChestPainType" : [0],        # ASY (Asymptomatic)
    "RestingBP"     : [140],
    "Cholesterol"   : [250],
    "FastingBS"     : [1],        # Fasting BS > 120
    "RestingECG"    : [1],        # Normal
    "MaxHR"         : [130],
    "ExerciseAngina": [1],        # Yes
    "Oldpeak"       : [2.0],
    "ST_Slope"      : [1],        # Flat
})

new_patient_sc = scaler.transform(new_patient)
prediction  = best_rf.predict(new_patient_sc)[0]
probability = best_rf.predict_proba(new_patient_sc)[0][1]

print(f"\nPatient data: {new_patient.to_dict('records')[0]}")
print(f"\nPrediction  : {'⚠️  HEART DISEASE DETECTED' if prediction == 1 else '✅ Normal'}")
print(f"Probability : {probability:.2%} chance of Heart Disease")


# ============================================================
# STEP 11 — SUMMARY
# ============================================================
print("\n" + "="*65)
print("PROJECT SUMMARY")
print("="*65)
print(f"Dataset        : 918 patients, 11 features, binary target")
print(f"Best Model     : Tuned Random Forest")
print(f"Test Accuracy  : {accuracy_score(y_test, y_pred_best):.2%}")
print(f"AUC-ROC Score  : {roc_auc_score(y_test, y_proba_best):.4f}")
print(f"Key Features   : {', '.join(importances_sorted.head(3).index.tolist())}")
print("="*65)
print("""
Steps completed:
  ✅  Step 1  — Library imports
  ✅  Step 2  — Dataset loading & description
  ✅  Step 3  — Exploratory Data Analysis (EDA + plots)
  ✅  Step 4  — Data Preprocessing (encoding, scaling, split)
  ✅  Step 5  — 7 models trained & compared
  ✅  Step 6  — Hyperparameter tuning (GridSearchCV)
  ✅  Step 7  — Confusion matrix, classification report, ROC curve
  ✅  Step 8  — Feature importance analysis
  ✅  Step 9  — All-models ROC comparison
  ✅  Step 10 — Demo prediction on new patient
""")

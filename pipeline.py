"""
CASE STUDY 2 — Employee Attrition Prediction
Yusuf's contribution: Phase 3 (Feature Engineering & Preprocessing),
Phase 4 (Model Development - Classification), Phase 5 (Model Evaluation & Interpretation)

Dataset: IBM HR Analytics Employee Attrition & Performance (Kaggle)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sns.set_style("whitegrid")

import os
# Portable paths: everything is relative to wherever this script lives,
# so it runs on any machine as long as the CSV sits in the same folder.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# LOAD DATA (output of Phase 1/2 in the real pipeline; loading raw file here
# since Phase 3 needs a runnable starting point)
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "WA_Fn-UseC_-HR-Employee-Attrition.csv")
df = pd.read_csv(DATA_PATH)
print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

# ===========================================================================
# PHASE 3 — FEATURE ENGINEERING & DATA PREPROCESSING
# ===========================================================================
print("\n" + "=" * 70)
print("PHASE 3: FEATURE ENGINEERING & PREPROCESSING")
print("=" * 70)

data = df.copy()

# --- 3.1 Drop columns with no predictive value -----------------------------
# EmployeeCount and StandardHours are constant across all rows.
# Over18 is constant ('Y' for everyone). EmployeeNumber is just a row ID.
drop_cols = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
data = data.drop(columns=drop_cols)
print(f"Dropped constant/ID columns: {drop_cols}")

# --- 3.2 Encode the target ---------------------------------------------------
data["Attrition"] = data["Attrition"].map({"Yes": 1, "No": 0})
print("Encoded target: Attrition -> 1 (Yes) / 0 (No)")

# --- 3.3 Encode categorical predictors --------------------------------------
# BusinessTravel has a natural order -> ordinal encoding
travel_map = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
data["BusinessTravel"] = data["BusinessTravel"].map(travel_map)

# Binary categoricals -> map to 0/1
data["Gender"] = data["Gender"].map({"Male": 1, "Female": 0})
data["OverTime"] = data["OverTime"].map({"Yes": 1, "No": 0})

# Nominal categoricals with 3+ unordered categories -> one-hot encode
nominal_cols = ["Department", "EducationField", "JobRole", "MaritalStatus"]
data = pd.get_dummies(data, columns=nominal_cols, drop_first=True)
print(f"Ordinal-encoded: BusinessTravel | Binary-encoded: Gender, OverTime")
print(f"One-hot encoded: {nominal_cols}")

# --- 3.4 Engineer new features ----------------------------------------------
data["TenureRatio"] = data["YearsAtCompany"] / (data["TotalWorkingYears"] + 1)
data["AvgSatisfaction"] = data[
    ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
].mean(axis=1)
data["IncomePerYearExp"] = data["MonthlyIncome"] / (data["TotalWorkingYears"] + 1)
data["PromotionGap"] = data["YearsSinceLastPromotion"] / (data["YearsAtCompany"] + 1)
print("Engineered features: TenureRatio, AvgSatisfaction, IncomePerYearExp, PromotionGap")

print(f"\nFinal feature matrix shape: {data.shape}")

# --- 3.5 Train/test split (stratified, since target is imbalanced) ---------
X = data.drop(columns=["Attrition"])
y = data["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
print(f"Attrition rate - Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")

# --- 3.6 Scale numeric features (fit on TRAIN only, avoid leakage) ---------
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
print("Scaled all features with StandardScaler (fit on training data only)")

feature_names = X.columns.tolist()

# ===========================================================================
# PHASE 4 — MODEL DEVELOPMENT (CLASSIFICATION)
# ===========================================================================
print("\n" + "=" * 70)
print("PHASE 4: MODEL DEVELOPMENT")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", max_depth=8, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=RANDOM_STATE),
}

# sample weights for Gradient Boosting (no native class_weight param)
gb_sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}
fitted_models = {}

for name, model in models.items():
    if name == "Gradient Boosting":
        scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train_scaled, y_train, sample_weight=gb_sample_weight)
    else:
        scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train_scaled, y_train)
    cv_results[name] = scores
    fitted_models[name] = model
    print(f"{name:22s} 5-fold CV ROC-AUC: {scores.mean():.3f} (+/- {scores.std():.3f})")

# ===========================================================================
# PHASE 5 — MODEL EVALUATION & INTERPRETATION
# ===========================================================================
print("\n" + "=" * 70)
print("PHASE 5: MODEL EVALUATION & INTERPRETATION")
print("=" * 70)

results_table = []
roc_data = {}

for name, model in fitted_models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results_table.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1": f1, "ROC-AUC": auc
    })

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["No Attrition", "Attrition"]))

results_df = pd.DataFrame(results_table).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print("\nMODEL COMPARISON (sorted by ROC-AUC):")
print(results_df.to_string(index=False))
results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)

best_model_name = results_df.iloc[0]["Model"]
best_model = fitted_models[best_model_name]
print(f"\nBest model by ROC-AUC: {best_model_name}")

# --- 5.1 Confusion matrices --------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (name, model) in zip(axes, fitted_models.items()):
    y_pred = model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], cbar=False)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150)
plt.close()

# --- 5.2 ROC curves -----------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Attrition Classifiers")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()

# --- 5.3 Model comparison bar chart -------------------------------------------
plt.figure(figsize=(9, 5))
melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
plt.title("Model Comparison Across Metrics (Test Set)")
plt.ylim(0, 1)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=150)
plt.close()

# --- 5.4 Feature importance (Random Forest) -----------------------------------
rf_importance = pd.Series(fitted_models["Random Forest"].feature_importances_, index=feature_names)
rf_importance = rf_importance.sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(x=rf_importance.values, y=rf_importance.index, color="steelblue")
plt.title("Top 15 Features Driving Attrition (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance_rf.png", dpi=150)
plt.close()

# --- 5.5 Feature importance (Gradient Boosting) --------------------------------
gb_importance = pd.Series(fitted_models["Gradient Boosting"].feature_importances_, index=feature_names)
gb_importance = gb_importance.sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(x=gb_importance.values, y=gb_importance.index, color="darkorange")
plt.title("Top 15 Features Driving Attrition (Gradient Boosting)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance_gb.png", dpi=150)
plt.close()

# --- 5.6 Logistic regression coefficients (direction of effect) ---------------
lr_coef = pd.Series(fitted_models["Logistic Regression"].coef_[0], index=feature_names)
lr_coef_sorted = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index).head(15)

plt.figure(figsize=(8, 6))
colors = ["crimson" if v > 0 else "seagreen" for v in lr_coef_sorted.values]
sns.barplot(x=lr_coef_sorted.values, y=lr_coef_sorted.index, palette=colors)
plt.title("Top 15 Logistic Regression Coefficients\n(red = increases attrition risk, green = decreases it)")
plt.xlabel("Coefficient (standardized features)")
plt.tight_layout()
plt.savefig(f"{OUT}/lr_coefficients.png", dpi=150)
plt.close()

print(f"\nAll plots and results saved to {OUT}")
print("\nTop 10 features (Random Forest):")
print(rf_importance.head(10).to_string())
print("\nTop 10 logistic regression coefficients (by magnitude):")
print(lr_coef_sorted.head(10).to_string())

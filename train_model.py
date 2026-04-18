"""
Train multiple classification models on the credit dataset,
compare performance, and save the best model + artifacts.
"""

import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)

# --- Classifiers ---
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# ── 1. Load data ────────────────────────────────────────────
df = pd.read_csv("credit (3) (1).csv")
print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['approved'].value_counts()}\n")

# ── 2. Features / Target split ──────────────────────────────
X = df.drop("approved", axis=1)
y = df["approved"]

feature_names = X.columns.tolist()

# ── 3. Train / Test split (stratified) ──────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. Scaling ──────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# ── 5. Define classifiers ───────────────────────────────────
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
}

# ── 6. Train & evaluate ────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, clf in classifiers.items():
    # Cross-validation on training set
    cv_scores = cross_val_score(clf, X_train_sc, y_train, cv=cv, scoring="accuracy")

    # Fit on full training set
    clf.fit(X_train_sc, y_train)
    y_pred = clf.predict(X_test_sc)
    y_proba = clf.predict_proba(X_test_sc)[:, 1] if hasattr(clf, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0

    results.append({
        "Model": name,
        "CV Accuracy (mean)": round(cv_scores.mean(), 4),
        "CV Accuracy (std)": round(cv_scores.std(), 4),
        "Test Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4),
        "ROC AUC": round(auc, 4),
    })

    print(f"{name:25s}  |  CV Acc: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  |  Test Acc: {acc:.4f}  |  F1: {f1:.4f}  |  AUC: {auc:.4f}")

# ── 7. Results DataFrame ───────────────────────────────────
results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n" + results_df.to_string(index=False))

# ── 8. Pick best model (by F1 Score) ───────────────────────
best_row = results_df.sort_values("F1 Score", ascending=False).iloc[0]
best_model_name = best_row["Model"]
best_model = classifiers[best_model_name]
print(f"\n✅ Best model: {best_model_name}  (F1={best_row['F1 Score']}, AUC={best_row['ROC AUC']})")

# ── 9. Save artifacts ──────────────────────────────────────
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
results_df.to_csv("model_results.csv", index=False)

# Save metadata
meta = {
    "best_model": best_model_name,
    "features": feature_names,
    "target": "approved",
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# Save confusion matrix for best model
y_pred_best = best_model.predict(X_test_sc)
cm = confusion_matrix(y_test, y_pred_best).tolist()
with open("confusion_matrix.json", "w") as f:
    json.dump(cm, f)

print("\nArtifacts saved: best_model.pkl, scaler.pkl, model_results.csv, model_meta.json, confusion_matrix.json")

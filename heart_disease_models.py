# Heart disease prediction with Logistic Regression, Random Forest and XGBoost
# Educational/research use only: NOT a medical diagnosis.
import pandas as pd, numpy as np, joblib
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, roc_curve)
from xgboost import XGBClassifier

# 1. LOAD DATA (utf-8-sig strips the hidden BOM character at the start of your file)
df = pd.read_csv("heart.csv", encoding="utf-8-sig")
df.columns = df.columns.str.strip()
print(df.shape); print(df.head()); print("Missing:", df.isnull().sum().sum())
df = df.drop_duplicates()                      # 1 duplicate row in this dataset

# 2. FEATURES / TARGET  (target: 1 = heart disease, 0 = none)
X, y = df.drop(columns="target"), df["target"]
numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
sns.countplot(x=y); plt.title("Heart disease distribution"); plt.show()

# 3. STRATIFIED 80/20 SPLIT (split before any fitting -> no leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Scaling/encoding lives inside the pipeline, so it is fitted on training data only
def prep():
    return ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])

# 4. THE THREE MODELS + HYPERPARAMETER SEARCH (5-fold stratified CV, scored on recall)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 3, 5, 8],
         "model__min_samples_split": [2, 5, 10], "model__min_samples_leaf": [1, 2, 4]}),
    "XGBoost": (
        XGBClassifier(eval_metric="logloss", random_state=42),
        {"model__learning_rate": [0.01, 0.05, 0.1], "model__max_depth": [2, 3, 5],
         "model__n_estimators": [100, 200, 300], "model__subsample": [0.6, 0.8, 1.0]}),
}
best, rows = {}, []
plt.figure(figsize=(6, 5))
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, (clf, grid)) in zip(axes, models.items()):
    pipe = Pipeline([("prep", prep()), ("model", clf)])
    search = RandomizedSearchCV(pipe, grid, n_iter=15, scoring="recall", cv=cv,
                                random_state=42, n_jobs=-1).fit(X_train, y_train)
    m = best[name] = search.best_estimator_
    pred, proba = m.predict(X_test), m.predict_proba(X_test)[:, 1]
    print(f"\n=== {name} ===\nBest params: {search.best_params_}")
    print(classification_report(y_test, pred, target_names=["No disease", "Disease"]))
    rows.append([name, accuracy_score(y_test, pred), precision_score(y_test, pred),
                 recall_score(y_test, pred), f1_score(y_test, pred),
                 roc_auc_score(y_test, proba)])
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                cbar=False, ax=ax); ax.set_title(name)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.figure(1); fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={rows[-1][-1]:.3f})")
plt.figure(1); plt.plot([0, 1], [0, 1], "k--"); plt.legend(); plt.title("ROC curves")
plt.xlabel("False positive rate"); plt.ylabel("Recall"); plt.show()
plt.figure(fig.number); plt.tight_layout(); plt.show()

# 5. COMPARISON TABLE
table = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall",
                                    "F1-score", "ROC-AUC"]).set_index("Model").round(3)
print("\n", table)
best_name = table.sort_values(["Recall", "F1-score"], ascending=False).index[0]
print("Best model (recall first, then F1):", best_name)

# 6. SAVE MODELS (each file includes preprocessing + model)
joblib.dump(best["Logistic Regression"], "logistic_regression.pkl")
joblib.dump(best["Random Forest"], "random_forest.pkl")
joblib.dump(best["XGBoost"], "xgboost_model.pkl")
joblib.dump(best[best_name], "best_heart_disease_model.pkl")

# 7. PREDICTION FUNCTION
def predict_disease(patient: dict, model_path="best_heart_disease_model.pkl"):
    """patient: dict with all 13 features. Returns predicted class + probability."""
    missing = [c for c in X.columns if c not in patient]
    if missing:
        return {"error": f"Missing features: {missing}"}
    try:
        row = pd.DataFrame([patient])[list(X.columns)].astype(float)
    except (ValueError, TypeError):
        return {"error": "All feature values must be numeric."}
    proba = float(joblib.load(model_path).predict_proba(row)[0, 1])
    return {"predicted_class": int(proba >= 0.5),
            "result": "Heart disease likely" if proba >= 0.5 else "Heart disease unlikely",
            "probability": round(proba, 3),
            "note": "Educational use only; not a medical diagnosis."}

example = {"age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233, "fbs": 1,
           "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 0,
           "ca": 0, "thal": 1}
print("\nPrediction:", predict_disease(example))

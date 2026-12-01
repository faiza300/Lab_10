import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 60 / 20 / 20 stratified split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
print("Train/Val/Test rows:", len(X_train), "/", len(X_val), "/", len(X_test))

def make_pipeline(model):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    return Pipeline([("prepare", preprocessing), ("model", model)])

candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})",
                       make_pipeline(KNeighborsClassifier(n_neighbors=k))))
for d in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={d})",
                       make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42))))

print("\nValidation F1-scores:")
best_name, best_model, best_f1 = None, None, -1
for name, pipe in candidates:
    pipe.fit(X_train, y_train)
    f = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    print(f"{name}: {f:.3f}")
    if f > best_f1:
        best_name, best_model, best_f1 = name, pipe, f

print("\nChosen classifier and setting:", best_name)

# Evaluate ONLY the chosen model on the test set
pred = best_model.predict(X_test)
prob = best_model.predict_proba(X_test)[:, 1]
print("\nFinal test results")
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, pred, zero_division=0), 3))
print("F1-score:", round(f1_score(y_test, pred, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 3))
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score,
                             recall_score, f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

def run(depth):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    p = round(precision_score(y_test, pred, zero_division=0), 3)
    r = round(recall_score(y_test, pred, zero_division=0), 3)
    f = round(f1_score(y_test, pred, zero_division=0), 3)
    a = round(roc_auc_score(y_test, prob), 3)
    print(f"\nDepth {depth}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("Precision:", p)
    print("Recall:", r)
    print("F1-score:", f)
    print("ROC-AUC:", a)
    return f, a

f4, a4 = run(4)
f8, a8 = run(8)

print("\nComparison")
print("depth | F1-score | ROC-AUC")
print(f"4     | {f4}    | {a4}")
print(f"8     | {f8}    | {a8}")

better = 4 if f4 > f8 else 8 if f8 > f4 else "Both depths have equal"
print(f"\nDepth {better} has the better test F1-score.")
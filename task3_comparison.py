import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# First split: 60% training and 40% temporary (validation + test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
# Second split: divide temporary equally, giving 20% validation and 20% test overall
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

preprocessor = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})",
                      KNeighborsClassifier(n_neighbors=k)))
for depth in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={depth})",
                      DecisionTreeClassifier(max_depth=depth, random_state=42)))

scores = []
for name, classifier in candidates:
    pipeline = Pipeline([
        ("prepare", preprocessor),
        ("classifier", classifier)
    ])
    pipeline.fit(X_train, y_train)
    val_pred = pipeline.predict(X_val)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)
    scores.append((name, val_f1, pipeline))
    print(f"{name}: Validation F1-score = {val_f1:.3f}")

best_name, best_f1, best_model = max(scores, key=lambda item: item[1])
print("\nChosen classifier:", best_name)
print("Selected validation F1-score:", round(best_f1, 3))

# Final evaluation is performed once on the untouched test set
test_pred = best_model.predict(X_test)
test_prob = best_model.predict_proba(X_test)[:, 1]
print("\n===== Final Test Results =====")
print("Confusion matrix:\n", confusion_matrix(y_test, test_pred))
print("Precision:", round(precision_score(y_test, test_pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, test_pred, zero_division=0), 3))
print("F1-score:", round(f1_score(y_test, test_pred, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, test_prob), 3))

print("\nConclusion:")
print("False negatives are customers who actually subscribed but were predicted as no.")
print("Recall measures how many actual yes customers the model successfully finds.")
print("Higher recall can reduce missed potential subscribers, but may increase false positives.")

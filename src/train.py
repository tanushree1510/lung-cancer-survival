import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from joblib import dump

from src.preprocess import preprocess_data

# Load & preprocess data
X, y, scaler, encoders = preprocess_data("data/dataset_med.csv")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

best_model = None
best_score = 0

print("Training models...\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)

    print(f"{name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC: {roc:.4f}")
    print(classification_report(y_test, preds))
    print("-" * 50)

    if roc > best_score:
        best_score = roc
        best_model = model

# Save best model
dump(best_model, "models/best_model.pkl")
dump(scaler, "models/scaler.pkl")
dump(encoders, "models/encoders.pkl")

print("Best model saved successfully!")

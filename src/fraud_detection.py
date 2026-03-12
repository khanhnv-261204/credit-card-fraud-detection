import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import SMOTE


# ==============================
# 1. Load + Preprocess Data
# ==============================

ROOT_DIR = Path(__file__).resolve().parent.parent

data_path = ROOT_DIR / "data" / "raw" / "creditcard.csv"

df = pd.read_csv(data_path)

# Scale Amount
scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Handle imbalance
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train, y_train
)

# ==============================
# 2. Train Model
# ==============================

from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    n_jobs=-1
)

model.fit(X_train_resampled, y_train_resampled)

# lg_model = LogisticRegression(
#     max_iter=1000,
#     class_weight="balanced",
#     random_state=42
# )

# lg_model.fit(X_train_resampled, y_train_resampled)

# ==============================
# 3. Evaluate Model
# ==============================

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

print("Model evaluation completed.")

# y_pred_lg = lg_model.predict(X_test)

# print(classification_report(y_test, y_pred_lg))

# print("Model evaluation completed.")

# Confusion Matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(f"confusion matrix:\n{cm}")

# ROC Curve
from sklearn.metrics import roc_auc_score

roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
print(f"ROC AUC Score: {roc_auc:.4f}")

# Save Model
import joblib

joblib.dump(model, "D:\\Python\\credit-card-fraud-detection\\models\\fraud_model.pkl")
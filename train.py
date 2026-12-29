import json
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier


# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "model_config.json") as f:
    config = json.load(f)

features = [
    "type",
    "log_amount",
    "hour_sin",
    "hour_cos"
]

target = "isfraud"


# 2. Load data
print("Loading dataset...")

df = pd.read_csv(
    BASE_DIR / "data/paysim.csv",
    usecols=["step", "type", "amount", "isFraud"],
    dtype={
        "step": "int16",
        "type": "category",
        "isFraud": "int8"
    }
)

df.columns = df.columns.str.lower()


# 3. Feature engineering
print("Preparing features...")

df["log_amount"] = np.log1p(df["amount"])

df["hour"] = (df["step"] - 1) % 24

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)


# 4. Chronological splitting
df = df.sort_values("step")

n = len(df)
n_val = int(n * 0.2)
n_test = int(n * 0.2)
n_train = n - n_val - n_test

steps = df["step"]

train_end = steps.searchsorted(
    steps.iloc[n_train - 1], side="right"
)

val_end = steps.searchsorted(
    steps.iloc[n_train + n_val - 1], side="right"
)

df_train = df.iloc[:train_end]
df_val = df.iloc[train_end:val_end]
df_test = df.iloc[val_end:]


# 5. Handle class imbalance
fraud = df_train[df_train[target] == 1]

legitimate = df_train[df_train[target] == 0].sample(
    n=200000,
    random_state=42
)

train_sample = pd.concat([fraud, legitimate])

X_train = train_sample[features]
y_train = train_sample[target]

X_val = df_val[features]
y_val = df_val[target]

X_test = df_test[features]
y_test = df_test[target]

scale_pos_weight = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)


# 6. Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["type"]),

    ("num", StandardScaler(),
     ["log_amount", "hour_sin", "hour_cos"])
])


# 7. Train the final model
print("Training XGBoost...")

model = Pipeline([
    ("preprocessor", preprocessor),

    ("model", XGBClassifier(
        n_estimators=150,
        max_depth=config["max_depth"],
        learning_rate=config["learning_rate"],
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    ))
])

model.fit(X_train, y_train)


# 8. Select threshold on validation data
val_prob = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

threshold = float(thresholds[np.argmax(f1_scores)])

print("Notebook threshold:", config["threshold"])
print("Reproduced threshold:", threshold)


# 9. Evaluate final model
test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (test_prob >= threshold).astype(int)

print("ROC AUC:", roc_auc_score(y_test, test_prob))

print("Average Precision:",
      average_precision_score(y_test, test_prob))

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_pred))


# 10. Save the retrained model
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

joblib.dump({
    "model": model,
    "threshold": threshold,
    "features": features
}, models_dir / "fraud_detection_retrained.joblib")

print("Model training and saving completed.")
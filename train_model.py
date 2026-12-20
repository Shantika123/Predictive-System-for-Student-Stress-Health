import logging
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample

logging.basicConfig(level=logging.INFO, format="%(message)s")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "updated_stress_levels.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATASET_PATH)

# Some answers are missing (blank). Treat a blank answer as its own category
# instead of letting NaN break the label encoders.
df = df.fillna("Not answered")

logging.info("Stress Level distribution:\n%s", df["Stress Level"].value_counts())

# Encode categorical features and target
# (Text columns are detected as "not numeric", which works with both old and new pandas versions)
label_encoders = {col: LabelEncoder() for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])}
for col, le in label_encoders.items():
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop("Stress Level", axis=1)
y = df["Stress Level"]
feature_names = list(X.columns)

# Split FIRST, then balance only the training data.
# (Balancing before splitting puts copies of the same rows in both train and test,
# which makes the accuracy look better than it really is.)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


def balance(X_part, y_part):
    """Upsample the minority class so both classes have the same number of rows."""
    data = pd.concat([X_part, y_part], axis=1)
    counts = data["Stress Level"].value_counts()
    majority = data[data["Stress Level"] == counts.idxmax()]
    minority = data[data["Stress Level"] == counts.idxmin()]
    minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=42)
    balanced = pd.concat([majority, minority_up])
    return balanced.drop("Stress Level", axis=1), balanced["Stress Level"]


X_train_bal, y_train_bal = balance(X_train, y_train)

# Train and evaluate on the untouched test set
model = RandomForestClassifier(random_state=42)
model.fit(X_train_bal, y_train_bal)
y_pred = model.predict(X_test)

target_names = list(label_encoders["Stress Level"].classes_)
logging.info("Test accuracy: %.3f", accuracy_score(y_test, y_pred))
logging.info("\n%s", classification_report(y_test, y_pred, target_names=target_names))

# Final model: train on ALL data (balanced) for use in the app
X_all_bal, y_all_bal = balance(X, y)
model.fit(X_all_bal, y_all_bal)

joblib.dump(model, os.path.join(MODEL_DIR, "stress_model.pkl"))
joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))

print("Model, encoders, and feature names saved to the model/ folder.")

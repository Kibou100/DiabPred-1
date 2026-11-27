from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
MODEL_PATH = HERE / "model.joblib"

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
# In this dataset a 0 in these columns really means "not measured"
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def train():
    df = pd.read_csv(HERE / "diabetes.csv")
    df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0, float("nan"))

    X, y = df[FEATURES], df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, random_state=42),
    )
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    joblib.dump(model, MODEL_PATH)
    return accuracy


if __name__ == "__main__":
    print(f"Test accuracy: {train():.1%}")
    print(f"Model saved to {MODEL_PATH.name}")

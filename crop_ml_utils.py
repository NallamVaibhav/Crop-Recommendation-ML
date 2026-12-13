"""Data loading and machine-learning utilities for the crop recommender."""
from pathlib import Path
import json
import urllib.request

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Crop_recommendation.csv"
MODEL_FILE = BASE_DIR / "crop_recommendation_model.joblib"
METRICS_FILE = BASE_DIR / "model_metrics.json"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

# Public mirror of the commonly used 2,200-row Crop Recommendation dataset.
# If a compatible CSV is placed at DATA_FILE, the app uses that local file instead.
DATA_URLS = [
    "https://raw.githubusercontent.com/ravikant-diwakar/AgriSens/master/Datasets/Crop_recommendation.csv",
    "https://huggingface.co/spaces/Vivswaan/crop_recommendation/resolve/main/Crop_recommendation.csv",
]

ALIASES = {
    "nitrogen": "N", "n": "N",
    "phosphorus": "P", "phosphorous": "P", "p": "P",
    "potassium": "K", "k": "K",
    "temperature": "temperature", "temp": "temperature",
    "humidity": "humidity", "relative_humidity": "humidity",
    "ph": "ph", "p_h": "ph", "ph_value": "ph", "soil_ph": "ph",
    "rainfall": "rainfall", "rainfall_mm": "rainfall",
    "label": "label", "crop": "label", "crop_type": "label",
    "recommended_crop": "label",
}


def download_dataset(destination=DATA_FILE):
    """Download a public dataset mirror when no local CSV is available."""
    last_error = None
    for url in DATA_URLS:
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "CropRecommendationStudentProject/1.0"}
            )
            with urllib.request.urlopen(request, timeout=35) as response:
                content = response.read()
            if b"N" not in content[:500] or b"label" not in content[:500].lower():
                raise ValueError("Downloaded file does not look like the expected crop CSV.")
            destination.write_bytes(content)
            return destination
        except Exception as exc:  # Try the next mirror if this one fails.
            last_error = exc
    raise RuntimeError(
        "Could not download the crop dataset. Connect to the internet and retry, "
        "or download a compatible CSV manually and save it as "
        f"'{DATA_FILE.name}' in this project folder. Last error: {last_error}"
    )


def load_dataset(path=DATA_FILE):
    """Read and validate a crop CSV with the seven expected features and a label."""
    path = Path(path)
    if not path.exists():
        download_dataset(path)

    df = pd.read_csv(path)
    rename = {}
    for column in df.columns:
        normalized = str(column).strip().lower().replace(" ", "_").replace("-", "_")
        if normalized in ALIASES:
            rename[column] = ALIASES[normalized]
    df = df.rename(columns=rename)

    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(
            "This CSV does not have the features required by this ML model. "
            "Missing columns: " + ", ".join(missing) + ". Expected: "
            + ", ".join(FEATURES + [TARGET])
        )

    for feature in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
    df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df[df[TARGET] != ""]
    if len(df) < 20 or df[TARGET].nunique() < 2:
        raise ValueError("The dataset needs at least 20 valid rows and two crop labels.")
    return df


def train_model(data_path=DATA_FILE, model_path=MODEL_FILE):
    """Train a Random Forest classifier and save model plus evaluation metrics."""
    df = load_dataset(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250, random_state=42, n_jobs=-1,
        class_weight="balanced_subsample"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))

    metrics = {
        "model": "RandomForestClassifier",
        "accuracy": accuracy,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dataset_rows": int(len(df)),
        "number_of_crops": int(y.nunique()),
        "crop_labels": sorted(y.unique().tolist()),
        "features": FEATURES,
        "feature_ranges": {
            feature: [float(X[feature].min()), float(X[feature].max())]
            for feature in FEATURES
        },
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    joblib.dump({"model": model, "metrics": metrics, "features": FEATURES}, model_path)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def load_or_train_model():
    """Load the saved model, or train it automatically on first use."""
    if MODEL_FILE.exists():
        try:
            bundle = joblib.load(MODEL_FILE)
            if bundle.get("features") == FEATURES:
                return bundle["model"], bundle["metrics"]
        except Exception:
            pass
    return train_model()

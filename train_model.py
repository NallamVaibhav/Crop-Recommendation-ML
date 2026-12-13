"""Train and evaluate the crop recommendation Random Forest model."""
import argparse
from pathlib import Path
from crop_ml_utils import train_model, DATA_FILE


def main():
    parser = argparse.ArgumentParser(description="Train the crop recommendation ML model.")
    parser.add_argument("--data", default=str(DATA_FILE), help="Path to a compatible crop CSV")
    args = parser.parse_args()
    model, metrics = train_model(Path(args.data))
    print("Training completed")
    print(f"Dataset rows: {metrics['dataset_rows']}")
    print(f"Crop classes: {metrics['number_of_crops']}")
    print(f"Training rows: {metrics['train_rows']}")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Held-out test accuracy: {metrics['accuracy']:.2%}")
    print(f"Saved model: {Path(__file__).resolve().parent / 'crop_recommendation_model.joblib'}")
    print("Crop labels:", ", ".join(metrics["crop_labels"]))


if __name__ == "__main__":
    main()

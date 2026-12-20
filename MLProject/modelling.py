import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stroke Prediction Model in MLflow Project")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--min_samples_split", type=int, default=5)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "stroke_preprocessing"

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    X_train = train_df.drop(columns=["stroke"]).astype("float64")
    y_train = train_df["stroke"]
    X_test = test_df.drop(columns=["stroke"]).astype("float64")
    y_test = test_df["stroke"]

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=None,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }

        mlflow.log_params({
            "n_estimators": args.n_estimators,
            "min_samples_split": args.min_samples_split,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": "balanced",
        })
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.iloc[:5],
        )

        # Simpan run_id aktif agar langsung terbaca oleh GitHub Actions
        (base_dir / "latest_run_id.txt").write_text(run.info.run_id, encoding="utf-8")

        print(f"Run ID      : {run.info.run_id}")
        print(f"Test ROC-AUC: {metrics['roc_auc']:.4f} | Test F1: {metrics['f1_score']:.4f}")


if __name__ == "__main__":
    main()
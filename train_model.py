"""
Spam Email Detection - Model Training Pipeline

Expected dataset:
    emails.csv
with columns:
    text  -> email body/text
    spam  -> 0 (not spam), 1 (spam)

Run:
    python train_model.py
    python train_model.py --data path/to/emails.csv

Outputs:
    models/best_spam_model.joblib
    models/training_metadata.json
    reports/model_comparison.csv
    reports/confusion_matrix_<model>.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "emails.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
RANDOM_STATE = 42


def normalize_for_duplicate_check(text: str) -> str:
    """Normalize whitespace and case only for detecting duplicate messages."""
    text = str(text).lower()
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Put emails.csv beside train_model.py or pass --data PATH."
        )

    df = pd.read_csv(data_path)

    required_columns = {"text", "spam"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "spam"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].ne("")].copy()

    # Validate labels rather than silently converting unexpected values.
    df["spam"] = pd.to_numeric(df["spam"], errors="coerce")
    df = df.dropna(subset=["spam"]).copy()

    labels = set(df["spam"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(
            f"'spam' must contain only 0 and 1. Found labels: {sorted(labels)}"
        )
    df["spam"] = df["spam"].astype(int)

    if df["spam"].nunique() != 2:
        raise ValueError("The dataset must contain both classes: 0 and 1.")

    before = len(df)
    df["_duplicate_key"] = df["text"].map(normalize_for_duplicate_check)
    df = df.drop_duplicates(subset="_duplicate_key", keep="first").copy()
    removed = before - len(df)
    df = df.drop(columns="_duplicate_key").reset_index(drop=True)

    print("\nDATASET SUMMARY")
    print("-" * 55)
    print(f"Rows after cleaning:       {len(df):,}")
    print(f"Duplicate rows removed:    {removed:,}")
    print("\nClass distribution:")
    print(df["spam"].value_counts().rename(index={0: "Not spam", 1: "Spam"}))
    print("\nClass percentages:")
    print(
        (df["spam"].value_counts(normalize=True) * 100)
        .rename(index={0: "Not spam", 1: "Spam"})
        .round(2)
        .astype(str)
        .add("%")
    )

    return df


def build_models() -> dict[str, Pipeline]:
    """
    All text processing is inside each Pipeline.
    This ensures TF-IDF is fitted only on the relevant training fold.
    """
    def make_pipeline(classifier) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=30000,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )

    return {
        "Multinomial Naive Bayes": make_pipeline(
            MultinomialNB(alpha=0.1)
        ),
        "Logistic Regression": make_pipeline(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "Linear SVM": make_pipeline(
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
    }


def get_roc_auc(model: Pipeline, X_test, y_test) -> float:
    """ROC-AUC from probabilities when available, otherwise decision scores."""
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)
    return float(roc_auc_score(y_test, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare spam classifiers.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to emails.csv (default: beside this script).",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    X = df["text"]
    y = df["spam"]

    # Hold out test data. The test set is not used for model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nDATA SPLIT")
    print("-" * 55)
    print(f"Training emails: {len(X_train):,}")
    print(f"Testing emails:  {len(X_test):,}")

    models = build_models()
    results = []
    fitted_models = {}

    print("\nCROSS-VALIDATION AND TEST RESULTS")
    print("-" * 55)

    for model_name, model in models.items():
        print(f"\nTraining: {model_name}")

        # Select models using training data only.
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )
        cv_f1_mean = float(cv_scores.mean())
        cv_f1_std = float(cv_scores.std())

        # Fit on the complete training split, then evaluate once on held-out test.
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "model": model_name,
            "cv_f1_mean": cv_f1_mean,
            "cv_f1_std": cv_f1_std,
            "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_precision": float(
                precision_score(y_test, predictions, zero_division=0)
            ),
            "test_recall": float(
                recall_score(y_test, predictions, zero_division=0)
            ),
            "test_f1": float(
                f1_score(y_test, predictions, zero_division=0)
            ),
            "test_roc_auc": get_roc_auc(model, X_test, y_test),
        }
        results.append(metrics)
        fitted_models[model_name] = model

        print(f"  CV F1:       {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f})")
        print(f"  Test accuracy: {metrics['test_accuracy']:.4f}")
        print(f"  Test precision:{metrics['test_precision']:.4f}")
        print(f"  Test recall:   {metrics['test_recall']:.4f}")
        print(f"  Test F1:       {metrics['test_f1']:.4f}")
        print(f"  Test ROC-AUC:  {metrics['test_roc_auc']:.4f}")

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Not spam", "Spam"],
        )
        display.plot(values_format="d")
        plt.title(f"Confusion Matrix - {model_name}")
        plt.tight_layout()
        safe_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
        plt.savefig(REPORT_DIR / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=["Not spam", "Spam"],
                zero_division=0,
            )
        )

    results_df = pd.DataFrame(results).sort_values(
        by="cv_f1_mean", ascending=False
    )
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Choose using CV F1, not the held-out test score.
    best_name = str(results_df.iloc[0]["model"])
    best_model = fitted_models[best_name]
    model_path = MODEL_DIR / "best_spam_model.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "best_model": best_name,
        "selection_metric": "mean 5-fold cross-validation F1-score",
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "dataset_path": str(args.data.resolve()),
        "rows_after_cleaning_and_deduplication": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "class_mapping": {"0": "Not spam", "1": "Spam"},
        "comparison": results,
    }
    with open(MODEL_DIR / "training_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nBEST MODEL")
    print("-" * 55)
    print(f"Selected: {best_name}")
    print(f"Saved model: {model_path}")
    print(f"Comparison report: {REPORT_DIR / 'model_comparison.csv'}")
    print(f"Confusion matrices: {REPORT_DIR}")
    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()

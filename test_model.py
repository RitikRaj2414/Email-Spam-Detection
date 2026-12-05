
from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).parent / "models" / "best_spam_model.joblib"


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_predicts_valid_labels():
    model = joblib.load(MODEL_PATH)

    emails = [
        "Congratulations! You won a free prize. Claim now!",
        "Hello, please attend the meeting tomorrow."
    ]

    predictions = model.predict(emails)

    assert len(predictions) == 2
    assert all(int(value) in [0, 1] for value in predictions)

from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_spam_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "training_metadata.json"
REPORT_PATH = BASE_DIR / "reports" / "model_comparison.csv"

st.set_page_config(page_title="Email Spam Detector", page_icon="📧", layout="wide")

@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)


def get_label(value):
    try:
        return "SPAM" if int(value) == 1 else "NOT SPAM"
    except (TypeError, ValueError):
        return str(value).upper()


def explain_email(model, email, limit=8):
    """Return the strongest word contributions when the pipeline supports it."""
    try:
        steps = getattr(model, "named_steps", {})
        vectorizer = next((step for step in steps.values() if hasattr(step, "get_feature_names_out") and hasattr(step, "transform")), None)
        classifier = next((step for step in reversed(list(steps.values())) if hasattr(step, "coef_")), None)
        if vectorizer is None or classifier is None:
            return []
        matrix = vectorizer.transform([email])
        names = vectorizer.get_feature_names_out()
        weights = classifier.coef_[0]
        contributions = matrix.multiply(weights).toarray()[0]
        indices = contributions.nonzero()[0]
        ranked = sorted(indices, key=lambda i: abs(contributions[i]), reverse=True)[:limit]
        return [(str(names[i]), float(contributions[i])) for i in ranked]
    except Exception:
        return []


def predict_one(model, email):
    prediction = model.predict([email])[0]
    score = None
    score_name = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba([email])[0]
            classes = list(model.classes_)
            spam_index = classes.index(1) if 1 in classes else None
            if spam_index is not None:
                score = float(probabilities[spam_index])
                score_name = "Estimated spam probability"
        except Exception:
            pass
    elif hasattr(model, "decision_function"):
        try:
            score = float(model.decision_function([email])[0])
            score_name = "Model decision score"
        except Exception:
            pass
    return prediction, score, score_name


st.title("📧 Email Spam Detection")
st.caption("A machine-learning app that classifies emails as spam or genuine.")

if not MODEL_PATH.exists():
    st.error("The trained model was not found.")
    st.write("Please make sure this file exists: `models/best_spam_model.joblib`")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard totals are based on predictions made during this app session.
spam_count = sum(1 for item in st.session_state.history if item["prediction"] == "SPAM")
genuine_count = len(st.session_state.history) - spam_count

pages = st.tabs(["Dashboard", "Detect Email", "Batch Detection", "Model Performance", "About"])

with pages[0]:
    st.subheader("Dashboard")
    a, b, c = st.columns(3)
    a.metric("Emails checked this session", len(st.session_state.history))
    b.metric("Spam detected", spam_count)
    c.metric("Genuine detected", genuine_count)
    if st.session_state.history:
        st.metric("Spam share", f"{spam_count / len(st.session_state.history) * 100:.1f}%")
        st.markdown("#### Recent predictions")
        st.dataframe(pd.DataFrame(st.session_state.history).tail(10), use_container_width=True, hide_index=True)
        if st.button("Clear prediction history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Your prediction summary will appear here after you check an email.")

with pages[1]:
    st.subheader("Check one email")
    email_text = st.text_area("Paste the email text below", height=190, placeholder="Type or paste an email...")
    if st.button("Check Email", type="primary"):
        if not email_text.strip():
            st.warning("Please enter an email first.")
        else:
            prediction, score, score_name = predict_one(model, email_text)
            label = get_label(prediction)
            if label == "SPAM":
                st.error("🚨 Result: SPAM")
            else:
                st.success("✅ Result: NOT SPAM")
            if score is not None:
                if score_name == "Estimated spam probability":
                    st.write(f"{score_name}: **{score * 100:.2f}%**")
                else:
                    st.write(f"{score_name}: **{score:.4f}**")
            st.session_state.history.append({"email": email_text[:100], "prediction": label})
            terms = explain_email(model, email_text)
            if terms:
                st.markdown("#### Words influencing this prediction")
                term_df = pd.DataFrame(terms, columns=["Word", "Contribution"])
                term_df["Effect"] = term_df["Contribution"].apply(lambda x: "Pushes toward spam" if x > 0 else "Pushes toward genuine")
                st.dataframe(term_df[["Word", "Effect", "Contribution"]], use_container_width=True, hide_index=True)
            else:
                st.caption("Word-level explanations are not available for this saved model.")

with pages[2]:
    st.subheader("Classify a CSV file")
    st.write("Upload a CSV file containing a column named `text`.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            if "text" not in input_df.columns:
                st.error("The uploaded CSV must contain a column named `text`.")
            else:
                st.write("Preview of uploaded data")
                st.dataframe(input_df.head(), use_container_width=True)
                if st.button("Classify CSV", type="primary"):
                    texts = input_df["text"].fillna("").astype(str)
                    predictions = model.predict(texts.tolist())
                    output_df = input_df.copy()
                    output_df["prediction"] = [get_label(value) for value in predictions]
                    st.success(f"Finished classifying {len(output_df)} emails.")
                    st.dataframe(output_df, use_container_width=True)
                    st.download_button("Download classified CSV", output_df.to_csv(index=False).encode("utf-8"), file_name="classified_emails.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not read or classify this CSV: {exc}")

with pages[3]:
    st.subheader("Model Performance")
    if REPORT_PATH.exists():
        try:
            results = pd.read_csv(REPORT_PATH)
            st.dataframe(results, use_container_width=True, hide_index=True)
            numeric_cols = results.select_dtypes(include="number").columns.tolist()
            name_col = next((col for col in results.columns if col.lower() in ["model", "model_name", "classifier"]), None)
            metric_cols = [col for col in numeric_cols if col.lower() in ["accuracy", "precision", "recall", "f1", "f1_score", "roc_auc", "roc-auc"]]
            if name_col and metric_cols:
                chart_data = results.set_index(name_col)[metric_cols]
                st.markdown("#### Model comparison")
                st.bar_chart(chart_data)
        except Exception as exc:
            st.warning(f"Could not display the comparison report: {exc}")
    else:
        st.info("No model comparison report found at `reports/model_comparison.csv`.")

    if METADATA_PATH.exists():
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            with st.expander("Training details"):
                st.json(metadata)
        except Exception:
            pass

    image_files = []
    reports_dir = BASE_DIR / "reports"
    if reports_dir.exists():
        image_files = sorted(list(reports_dir.glob("*confusion*.png")) + list(reports_dir.glob("*confusion*.jpg")) + list(reports_dir.glob("*confusion*.jpeg")))
    if image_files:
        st.markdown("#### Confusion matrices")
        for image_path in image_files:
            st.image(str(image_path), caption=image_path.stem.replace("_", " ").title(), use_container_width=True)

with pages[4]:
    st.subheader("About this project")
    st.write("This project uses a trained machine-learning text classifier to identify spam emails.")
    st.markdown("**How to use it**")
    st.markdown("1. Open **Detect Email** and paste an email, or open **Batch Detection** to upload a CSV.\n2. Review the result.\n3. Open **Model Performance** to view the saved evaluation report.")
    st.caption("The model's predictions are automated and may not be correct for every email. Avoid uploading private or confidential messages to a public deployment.")

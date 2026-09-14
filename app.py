import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧"
)


# ==========================================
# TITLE
# ==========================================

st.title("📧 Spam Email Detector")

st.write(
    "Enter an email below and the machine learning model "
    "will predict whether it is spam or not spam."
)


# ==========================================
# TRAIN MODEL
# ==========================================

@st.cache_resource
def train_model():

    df = pd.read_csv(
        r"C:\Users\Maadurga computer\Desktop\spam-detectio\emails.csv"
    )

    # Remove empty emails
    df = df.dropna(subset=["text", "spam"])

    X = df["text"].astype(str)
    y = df["spam"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Naive Bayes
    model = MultinomialNB(alpha=0.1)

    model.fit(X_train_tfidf, y_train)

    # Accuracy
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    return model, vectorizer, accuracy


model, vectorizer, accuracy = train_model()


# ==========================================
# SHOW MODEL ACCURACY
# ==========================================

st.info(f"🤖 Model Accuracy: {accuracy * 100:.2f}%")


# ==========================================
# EMAIL INPUT
# ==========================================

email = st.text_area(
    "Enter your email:",
    height=200,
    placeholder="Paste your email here..."
)


# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 Check Email"):

    if email.strip() == "":
        st.warning("⚠️ Please enter an email first.")

    else:

        email_tfidf = vectorizer.transform([email])

        prediction = model.predict(email_tfidf)[0]

        # Probability
        probability = model.predict_proba(email_tfidf)[0]

        spam_probability = probability[1] * 100

        # Additional suspicious words
        suspicious_words = [
            "won",
            "winner",
            "prize",
            "lottery",
            "bank details",
            "bank account",
            "account details",
            "password",
            "otp",
            "click here",
            "claim",
            "congratulations",
            "million",
            "lakh",
            "lakhs",
            "urgent",
            "money",
            "cash",
            "reward"
        ]

        email_lower = email.lower()

        found_words = [
            word for word in suspicious_words
            if word in email_lower
        ]

        # Strong scam indicators
        if len(found_words) >= 2:

            prediction = 1

        # Display result
        if prediction == 1:

            st.error("🚨 SPAM EMAIL")

            st.write(
                f"Spam probability: **{spam_probability:.2f}%**"
            )

            if found_words:
                st.warning(
                    "⚠️ Suspicious words/phrases detected: "
                    + ", ".join(found_words)
                )

        else:

            st.success("✅ NOT SPAM")

            st.write(
                f"Spam probability: **{spam_probability:.2f}%**"
            )

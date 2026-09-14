import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("emails.csv")

print("Dataset loaded successfully!")
print("Total emails:", len(df))


# ==========================================
# 2. SEPARATE FEATURES AND LABEL
# ==========================================

X = df["text"]
y = df["spam"]


# ==========================================
# 3. SPLIT DATA INTO TRAINING AND TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))


# ==========================================
# 4. CONVERT TEXT INTO NUMBERS USING TF-IDF
# ==========================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ==========================================
# 5. TRAIN NAIVE BAYES MODEL
# ==========================================

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("Model training completed!")


# ==========================================
# 6. TEST MODEL
# ==========================================

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================================
# 7. FUNCTION TO PREDICT NEW EMAILS
# ==========================================

def predict_email(email):

    email_tfidf = vectorizer.transform([email])

    prediction = model.predict(email_tfidf)[0]

    if prediction == 1:
        return "SPAM"
    else:
        return "NOT SPAM"


# ==========================================
# 8. TEST WITH A NEW EMAIL
# ==========================================

print("\n" + "=" * 50)
print("       SPAM EMAIL DETECTOR")
print("=" * 50)

email = input("\nEnter an email to check:\n")

result = predict_email(email)

print("\nPrediction:", result)


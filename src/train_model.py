import re
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


# Words commonly seen in suspicious messages. Their presence alone does not
# prove that an email is phishing.
SUSPICIOUS_WORDS = [
    "urgent", "verify", "password", "account suspended", "click here",
    "confirm", "login", "update payment", "winner", "prize", "bank",
    "limited time", "immediately", "security alert"
]


def extract_features(email_text):
    """Create simple numeric features from the email text."""
    text = str(email_text)
    lower_text = text.lower()

    url_count = len(re.findall(r"https?://|www\\.", lower_text))
    keyword_count = sum(lower_text.count(word) for word in SUSPICIOUS_WORDS)
    email_count = len(re.findall(r"[\\w.+-]+@[\\w.-]+\\.[A-Za-z]{2,}", text))
    exclamation_count = text.count("!")
    text_length = len(text)

    return {
        "url_count": url_count,
        "keyword_count": keyword_count,
        "email_count": email_count,
        "exclamation_count": exclamation_count,
        "text_length": text_length,
    }


def main():
    project_root = Path(__file__).resolve().parents[1]
    dataset_path = project_root / "data" / "emails.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    data = pd.read_csv(dataset_path)
    required_columns = {"text", "label"}
    if not required_columns.issubset(data.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")

    data = data.dropna(subset=["text", "label"]).copy()
    data["label"] = data["label"].str.lower().str.strip()

    # Convert the text into numeric feature columns.
    numeric_features = pd.DataFrame(
        data["text"].apply(extract_features).tolist(),
        index=data.index
    )
    X_text = data["text"].astype(str)
    y = data["label"]

    if y.nunique() < 2:
        raise ValueError("The dataset must contain both phishing and safe emails.")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.25, random_state=42, stratify=y
    )

    X_train_num = numeric_features.loc[X_train_text.index]
    X_test_num = numeric_features.loc[X_test_text.index]

    # TF-IDF learns which words and phrases are useful.
    text_vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        max_features=3000
    )
    X_train_tfidf = text_vectorizer.fit_transform(X_train_text)
    X_test_tfidf = text_vectorizer.transform(X_test_text)

    # Combine text features and hand-crafted numeric features.
    from scipy.sparse import hstack, csr_matrix
    X_train = hstack([X_train_tfidf, csr_matrix(X_train_num.values)])
    X_test = hstack([X_test_tfidf, csr_matrix(X_test_num.values)])

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\\n===== PHISHING EMAIL DETECTION RESULTS =====")
    print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\\nConfusion Matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, predictions, labels=["phishing", "safe"]))
    print("\\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\\n===== TEST AN EMAIL =====")
    print("Paste an email message. Press Enter on an empty line to finish.")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "":
            break
        lines.append(line)

    if lines:
        email_text = "\\n".join(lines)
        new_tfidf = text_vectorizer.transform([email_text])
        new_numeric = csr_matrix(pd.DataFrame([extract_features(email_text)]).values)
        new_X = hstack([new_tfidf, new_numeric])
        result = model.predict(new_X)[0]
        print(f"\\nPrediction: {result.upper()}")
        print("Reminder: This is a demonstration model, not a security guarantee.")
    else:
        print("No email entered. Training and evaluation are complete.")


if __name__ == "__main__":
    main()

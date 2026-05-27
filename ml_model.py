import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/fake_job_postings.csv")
REQUIRED_COLUMNS = ["title", "company_profile", "description", "fraudulent"]


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        print(
            f"Error: Dataset not found at {DATA_PATH}.\n"
            "Download the Kaggle Fake Job Postings CSV and save it as:\n"
            "  data/fake_job_postings.csv"
        )
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        print(f"Error: CSV is missing required columns: {missing}")
        sys.exit(1)

    return df[REQUIRED_COLUMNS].fillna("")


def main() -> None:
    df = load_dataset()
    df["text"] = (
        df["title"] + " " + df["company_profile"] + " " + df["description"]
    )

    X = df["text"]
    y = df["fraudulent"]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:", accuracy)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("\nModel and vectorizer saved successfully!")


if __name__ == "__main__":
    main()

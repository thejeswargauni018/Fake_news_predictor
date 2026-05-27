# ============================================================
#  FAKE NEWS DETECTOR — End Semester Project
#  Uses: TF-IDF + Logistic Regression / Naive Bayes / PAC
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.pipeline import Pipeline
import re
import string
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────
#  1. LOAD DATA
# ─────────────────────────────────────────
def load_data(real_path: str, fake_path: str) -> pd.DataFrame:
    """
    Expects two CSV files (e.g. from Kaggle WELFake / ISOT dataset).
    Each CSV should have at least a 'title' and 'text' column.
    """
    real = pd.read_csv(real_path)
    fake = pd.read_csv(fake_path)

    real["label"] = 1   # 1 = REAL
    fake["label"] = 0   # 0 = FAKE

    df = pd.concat([real, fake], ignore_index=True)
    df = df.dropna(subset=["text"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    print(f"Dataset loaded: {len(df)} articles  |  Real: {real['label'].count()}  Fake: {fake['label'].count()}")
    return df


# ─────────────────────────────────────────
#  2. TEXT PREPROCESSING
# ─────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, extra whitespace."""
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)          # remove bracketed content
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'<.*?>+', '', text)           # remove HTML tags
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)         # remove words with numbers
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Combine title + text for richer signal
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df["content"] = df["content"].apply(clean_text)
    return df


# ─────────────────────────────────────────
#  3. BUILD & TRAIN MODELS
# ─────────────────────────────────────────
def build_pipelines() -> dict:
    """Return a dict of name → sklearn Pipeline."""
    tfidf_params = dict(
        max_df=0.7,        # ignore terms in >70% of docs (too common)
        min_df=5,          # ignore terms in <5 docs (too rare)
        ngram_range=(1, 2),# unigrams + bigrams
        max_features=50_000
    )

    return {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0))
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   MultinomialNB(alpha=0.1))
        ]),
        "Passive Aggressive": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   PassiveAggressiveClassifier(max_iter=50, C=0.5))
        ]),
    }


def train_and_evaluate(df: pd.DataFrame):
    X = df["content"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = build_pipelines()
    results = {}

    print("\n" + "="*60)
    print("  MODEL COMPARISON")
    print("="*60)

    best_model, best_acc = None, 0.0

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc   = accuracy_score(y_test, preds)
        cm    = confusion_matrix(y_test, preds)
        report= classification_report(y_test, preds,
                                      target_names=["FAKE", "REAL"])

        print(f"\n▶ {name}")
        print(f"  Accuracy : {acc*100:.2f}%")
        print(f"  Confusion Matrix (FAKE=0, REAL=1):")
        print(f"    {cm}")
        print(f"  Classification Report:\n{report}")

        results[name] = {"pipeline": pipe, "accuracy": acc, "cm": cm}

        if acc > best_acc:
            best_acc = acc
            best_model = (name, pipe)

    print("="*60)
    print(f"\n✅ Best model: {best_model[0]} ({best_acc*100:.2f}%)")
    return best_model[1], results


# ─────────────────────────────────────────
#  4. PREDICT ON NEW ARTICLE
# ─────────────────────────────────────────
def predict_article(model: Pipeline, article: str) -> None:
    """Pass raw text; model handles cleaning internally."""
    cleaned = clean_text(article)
    pred  = model.predict([cleaned])[0]
    proba = model.predict_proba([cleaned])[0] if hasattr(model["clf"], "predict_proba") else None

    label = "✅ REAL" if pred == 1 else "🚨 FAKE"
    print(f"\nPrediction : {label}")
    if proba is not None:
        print(f"Confidence : FAKE={proba[0]*100:.1f}%  REAL={proba[1]*100:.1f}%")


# ─────────────────────────────────────────
#  5. DEMO WITH SYNTHETIC DATA
#     (replace with real CSV paths for actual training)
# ─────────────────────────────────────────
def generate_demo_data(n=2000) -> pd.DataFrame:
    """
    Generates a tiny synthetic dataset so the code runs without a CSV.
    In your project, replace this with load_data() pointing to real CSVs.
    """
    np.random.seed(42)

    real_phrases = [
        "government announces new policy on economic reform",
        "scientists discover breakthrough in cancer treatment",
        "parliament passes legislation on climate change",
        "stock market rises amid positive economic data",
        "research study confirms health benefits of exercise",
        "united nations holds summit on global security",
        "central bank revises interest rate forecast",
        "new study shows vaccines are safe and effective",
    ]
    fake_phrases = [
        "shocking secret they don't want you to know",
        "celebrities caught in massive global conspiracy",
        "miracle cure doctors are hiding from patients",
        "government spraying chemicals to control minds",
        "billionaires secretly running the world economy",
        "exclusive whistleblower reveals hidden truth",
        "scientists bribed to suppress natural remedy",
        "you won't believe what happened at the white house",
    ]

    rows = []
    for _ in range(n // 2):
        base = np.random.choice(real_phrases)
        noise = " ".join(np.random.choice(
            ["the", "a", "in", "on", "report", "study", "said", "confirmed"],
            size=np.random.randint(5, 20)
        ))
        rows.append({"title": base, "text": base + " " + noise, "label": 1})

    for _ in range(n // 2):
        base = np.random.choice(fake_phrases)
        noise = " ".join(np.random.choice(
            ["amazing", "shocking", "secret", "hidden", "truth", "exposed", "revealed"],
            size=np.random.randint(5, 20)
        ))
        rows.append({"title": base, "text": base + " " + noise, "label": 0})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    # Add a fake content column (preprocess expects title+text)
    df["content"] = df["title"] + " " + df["text"]
    df["content"] = df["content"].apply(clean_text)
    return df


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":

    # ── Option A: Use real dataset CSVs ──────────────────────
    # Download from Kaggle: "WELFake" or "ISOT Fake News"
    # df = load_data("True.csv", "Fake.csv")
    # df = preprocess(df)

    # ── Option B: Demo with synthetic data ───────────────────
    print("Running with synthetic demo data.")
    print("For your project, swap in real CSVs (see comments in code).\n")
    df = generate_demo_data(n=2000)

    # Train & compare all models
    best_pipeline, all_results = train_and_evaluate(df)

    # Predict on user input or demo articles
    print("\n" + "─"*60)
    print("INPUT PREDICTION")
    print("─"*60)

    user_article = input("Enter article text to classify (leave blank to run demo examples): ").strip()
    if user_article:
        predict_article(best_pipeline, user_article)
    else:
        print("\nNo input provided. Running demo examples instead.")
        test_articles = [
            "The central government has announced a new infrastructure investment plan worth billions to boost employment and economic growth across rural regions.",
            "SHOCKING: Doctors are hiding a secret cure that BIG PHARMA doesn't want you to know about! Share before it gets deleted!",
        ]

        for article in test_articles:
            print(f"\nArticle: \"{article[:80]}...\"")
            predict_article(best_pipeline, article)


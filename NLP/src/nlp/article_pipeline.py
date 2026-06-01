import pandas as pd


def score_articles(df: pd.DataFrame, classifier) -> pd.DataFrame:
    """
    Score each article using the provided classifier.

    Expected classifier interface:
        classifier.predict_one(text: str) -> (score: float, label: str)

    Input DataFrame must contain either:
        - text_used
        - text_for_sentiment

    Output DataFrame will add:
        - score
        - label
        - signal
        - confidence
    """
    df = df.copy()

    text_column = None
    if "text_for_sentiment" in df.columns:
        text_column = "text_for_sentiment"
    elif "text_used" in df.columns:
        text_column = "text_used"
    else:
        raise ValueError(
            "Input DataFrame must contain either 'text_for_sentiment' or 'text_used' column."
        )

    scores = []
    labels = []
    signals = []
    confidences = []

    texts = df[text_column].fillna("").astype(str).tolist()

    if hasattr(classifier, "predict_batch"):
        results = classifier.predict_batch(texts)
    else:
        results = []
        for text in texts:
            if hasattr(classifier, "predict_with_metadata"):
                result = classifier.predict_with_metadata(text)
            else:
                score, label = classifier.predict_one(text)
                result = {
                    "score": score,
                    "label": label,
                    "signal": str(label).capitalize(),
                    "confidence": 1.0 if label != "neutral" else 0.5,
                }
            results.append(result)

    for result in results:
        if hasattr(classifier, "predict_with_metadata") or hasattr(classifier, "predict_batch"):
            scores.append(float(result["score"]))
            labels.append(str(result["label"]))
            signals.append(str(result["signal"]))
            confidences.append(float(result["confidence"]))

    df["score"] = scores
    df["label"] = labels
    df["signal"] = signals
    df["confidence"] = confidences

    return df


def print_article_sentiment_summary(df: pd.DataFrame) -> None:
    """
    Print quick summary of article-level sentiment results.
    """
    print("\nArticle Sentiment Summary")
    print("-------------------------")
    print(f"Shape: {df.shape}")

    if "label" in df.columns:
        print("Label distribution:")
        print(df["label"].value_counts(dropna=False))

    if "score" in df.columns:
        print("\nScore statistics:")
        print(df["score"].describe())

    preview_cols = [
        "title",
        "headline",
        "text_for_sentiment",
        "text_used",
        "score",
        "label",
        "signal",
        "confidence",
        "related_tickers",
        "tickers",
        "date",
    ]
    existing_cols = [col for col in preview_cols if col in df.columns]

    print("\nPreview article-level sentiment")
    print("-------------------------------")
    print(df[existing_cols].head(10))

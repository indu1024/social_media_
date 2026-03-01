from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

NLTK_AVAILABLE = True
try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except Exception:  # pragma: no cover
    NLTK_AVAILABLE = False


EMOTION_LEXICON = {
    "joy": {"love", "great", "amazing", "happy", "awesome", "friendly", "smooth"},
    "anger": {"frustrated", "angry", "terrible", "awful", "hate", "slow"},
    "sadness": {"sad", "disappointed", "cold", "bad", "worse"},
    "fear": {"scared", "risk", "unsafe", "crashes", "bug"},
    "surprise": {"surprise", "unexpected", "wow"},
    "trust": {"reliable", "helpful", "solved", "support"},
}

STOPWORDS = {
    "the", "a", "an", "and", "is", "was", "to", "for", "of", "in", "on", "it",
    "my", "our", "very", "with", "be", "have", "has", "had", "this", "that", "but",
    "not", "again", "now", "overall", "what", "would",
}

POSITIVE_WORDS = {
    "love", "great", "amazing", "happy", "awesome", "good", "helpful", "friendly", "smooth", "fast", "solved"
}
NEGATIVE_WORDS = {
    "slow", "cold", "frustrated", "expensive", "bad", "late", "crashes", "terrible", "awful", "hate"
}


class SimpleSentimentAnalyzer:
    def polarity_scores(self, text: str) -> dict[str, float]:
        tokens = text.split()
        pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
        neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
        total = max(len(tokens), 1)
        compound = max(min((pos - neg) / total * 2.0, 1.0), -1.0)
        return {"compound": compound}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"#[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def label_sentiment(score: float) -> str:
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def detect_emotion(text: str) -> str:
    tokens = text.split()
    scores: dict[str, int] = {}
    for emotion, words in EMOTION_LEXICON.items():
        scores[emotion] = sum(1 for t in tokens if t in words)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "neutral"


def word_counts_by_sentiment(df: pd.DataFrame, top_n: int = 100) -> pd.DataFrame:
    buckets: dict[str, Counter] = defaultdict(Counter)
    for _, row in df.iterrows():
        label = row["sentiment_label"]
        for token in row["clean_text"].split():
            if token not in STOPWORDS and len(token) > 2:
                buckets[label][token] += 1

    out_rows = []
    for label, counts in buckets.items():
        for word, freq in counts.most_common(top_n):
            out_rows.append({"sentiment_label": label, "word": word, "frequency": freq})
    return pd.DataFrame(out_rows)


def run(input_csv: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if NLTK_AVAILABLE:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
        print("Sentiment engine: NLTK VADER")
    else:
        sia = SimpleSentimentAnalyzer()
        print("Sentiment engine: built-in fallback (install nltk for VADER)")

    df = pd.read_csv(input_csv)
    required = {"date", "region", "topic", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["clean_text"] = df["text"].map(clean_text)
    df["sentiment_score"] = df["clean_text"].map(lambda t: sia.polarity_scores(t)["compound"])
    df["sentiment_label"] = df["sentiment_score"].map(label_sentiment)
    df["emotion"] = df["clean_text"].map(detect_emotion)
    df["day"] = df["date"].dt.date

    scored_path = output_dir / "sentiment_scored.csv"
    df.to_csv(scored_path, index=False)

    daily = (
        df.groupby("day", as_index=False)
        .agg(avg_sentiment=("sentiment_score", "mean"), volume=("text", "count"))
    )
    daily.to_csv(output_dir / "sentiment_daily_trend.csv", index=False)

    topic_region = (
        df.groupby(["topic", "region", "sentiment_label"], as_index=False)
        .agg(posts=("text", "count"), avg_sentiment=("sentiment_score", "mean"))
    )
    topic_region.to_csv(output_dir / "sentiment_by_topic_region.csv", index=False)

    emotions = (
        df.groupby(["day", "emotion"], as_index=False)
        .agg(posts=("text", "count"))
    )
    emotions.to_csv(output_dir / "emotion_trend.csv", index=False)

    wordcloud = word_counts_by_sentiment(df)
    wordcloud.to_csv(output_dir / "wordcloud_terms.csv", index=False)

    print(f"Wrote: {scored_path}")
    print(f"Wrote: {output_dir / 'sentiment_daily_trend.csv'}")
    print(f"Wrote: {output_dir / 'sentiment_by_topic_region.csv'}")
    print(f"Wrote: {output_dir / 'emotion_trend.csv'}")
    print(f"Wrote: {output_dir / 'wordcloud_terms.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run social media sentiment analysis")
    parser.add_argument("--input", default="data/sample_social_posts.csv", help="Input CSV path")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    run(Path(args.input), Path(args.output))

# Social Media Sentiment Analysis (Python + Tableau)

This project performs sentiment analysis on social media text and produces Tableau-ready datasets.

## Setup
```bash
cd /Users/indumathi/Documents/Playground/social_media_sentiment_analysis
python3 -m pip install -r requirements.txt
```

Optional (for NLTK VADER sentiment engine):
```bash
python3 -m pip install -r requirements-nltk.txt
```

## Run Analysis
```bash
python3 src/analyze_sentiment.py --input data/sample_social_posts.csv --output outputs
```

## Output Files
- `outputs/sentiment_scored.csv`: row-level data with sentiment score/label and emotion
- `outputs/sentiment_daily_trend.csv`: daily average sentiment and volume
- `outputs/sentiment_by_topic_region.csv`: sentiment aggregation by topic/region
- `outputs/emotion_trend.csv`: emotion trend over time
- `outputs/wordcloud_terms.csv`: term frequencies for word cloud

## Tableau
Use `tableau/dashboard_plan.md` to build the interactive dashboard.

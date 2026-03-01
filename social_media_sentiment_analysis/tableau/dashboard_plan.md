# Tableau Dashboard Plan

Data sources:
- outputs/sentiment_scored.csv
- outputs/sentiment_daily_trend.csv
- outputs/sentiment_by_topic_region.csv
- outputs/emotion_trend.csv
- outputs/wordcloud_terms.csv

Sheets to build:
1. Sentiment Trend (Line): day vs avg_sentiment
2. Sentiment Mix (Stacked Bar): topic vs posts colored by sentiment_label
3. Region Sentiment Heatmap: region x topic with avg_sentiment
4. Emotion Trend (Area/Line): day vs posts colored by emotion
5. Word Cloud: word size by frequency, filter by sentiment_label

Filters:
- date
- region
- topic
- sentiment_label
- platform

KPI cards:
- Total Posts
- % Positive
- % Negative
- Net Sentiment (avg sentiment score)

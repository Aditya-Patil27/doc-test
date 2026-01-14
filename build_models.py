from transformers import pipeline
import os

# Define the model names explicitly to ensure consistency
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SUMMARIZATION_MODEL = "sshleifer/distilbart-cnn-12-6"

print(f"⏳ Downloading Sentiment Model: {SENTIMENT_MODEL}...")
pipeline("sentiment-analysis", model=SENTIMENT_MODEL)

print(f"⏳ Downloading Summarization Model: {SUMMARIZATION_MODEL}...")
pipeline("summarization", model=SUMMARIZATION_MODEL)

print("✅ All models downloaded and cached successfully!")

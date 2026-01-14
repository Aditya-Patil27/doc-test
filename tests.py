import pytest
from transformers import pipeline

# Define constants (Must match your app.py)
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SUMMARIZATION_MODEL = "sshleifer/distilbart-cnn-12-6"

def test_sentiment_model_loading():
    """Test if Sentiment model loads and predicts correctly."""
    classifier = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    
    # Test Positive
    result_pos = classifier("I love this project!")[0]
    assert result_pos['label'] == "POSITIVE"
    assert result_pos['score'] > 0.9

    # Test Negative
    result_neg = classifier("This is a disaster.")[0]
    assert result_neg['label'] == "NEGATIVE"

def test_summarization_model_loading():
    """Test if Summarization model loads and returns text."""
    summarizer = pipeline("summarization", model=SUMMARIZATION_MODEL)
    
    input_text = """
    Docker is a set of platform as a service (PaaS) products that use OS-level virtualization to deliver software in packages called containers. 
    Containers are isolated from one another and bundle their own software, libraries and configuration files; 
    they can communicate with each other through well-defined channels. 
    All containers are run by a single operating system kernel and thus use fewer resources than virtual machines.
    """
    
    # Run summary
    result = summarizer(input_text, max_length=50, min_length=10, do_sample=False)
    summary_text = result[0]['summary_text']
    
    # Check if summary is actually generated
    assert len(summary_text) > 0
    # Check if summary is shorter than original
    assert len(summary_text) < len(input_text)

if __name__ == "__main__":
    print("Running tests...")
    # Manually run functions if pytest isn't installed
    try:
        test_sentiment_model_loading()
        print("✅ Sentiment Test Passed")
        test_summarization_model_loading()
        print("✅ Summarization Test Passed")
    except AssertionError as e:
        print(f"❌ Test Failed: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")

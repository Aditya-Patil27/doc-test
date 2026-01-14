import streamlit as st
from transformers import pipeline

# Constants for model names (Must match build_models.py)
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SUMMARIZATION_MODEL = "sshleifer/distilbart-cnn-12-6"

# 1. Page Configuration
st.set_page_config(
    page_title="AI Text Lab",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 The AI Text Lab")
st.markdown("### Two Models. One Docker Container.")

# 2. Load Models (Cached)
@st.cache_resource
def load_models():
    # We load specifically the models we downloaded in build_models.py
    sentiment_pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
    summarizer_pipe = pipeline("summarization", model=SUMMARIZATION_MODEL)
    return sentiment_pipe, summarizer_pipe

# Load models with a loading spinner
with st.spinner("Initializing AI Engines..."):
    try:
        sentiment_pipe, summarizer_pipe = load_models()
        st.success("System Ready!")
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# 3. Interface Tabs
tab1, tab2 = st.tabs(["😊 Sentiment Analysis", "📝 Text Summarization"])

# --- Tab 1: Sentiment ---
with tab1:
    st.subheader("Analyze Emotion")
    user_text = st.text_area("Enter text to analyze:", "Deploying Docker containers is surprisingly fun!", height=100)
    
    if st.button("Analyze Sentiment", type="primary"):
        if user_text:
            result = sentiment_pipe(user_text)[0]
            label = result['label']
            score = round(result['score'] * 100, 2)
            
            if label == "POSITIVE":
                st.success(f"**Positive** (Confidence: {score}%)")
            else:
                st.error(f"**Negative** (Confidence: {score}%)")
        else:
            st.warning("Please enter some text first.")

# --- Tab 2: Summarization ---
with tab2:
    st.subheader("Summarize Long Text")
    long_text = st.text_area("Enter a long paragraph:", height=200, placeholder="Paste a long article here...")
    
    if st.button("Summarize Text", type="primary"):
        if len(long_text) > 50:
            with st.spinner("Summarizing..."):
                # max_length controls how long the summary is
                summary_result = summarizer_pipe(long_text, max_length=130, min_length=30, do_sample=False)
                st.info(summary_result[0]['summary_text'])
        else:
            st.warning("Text is too short to summarize. Please enter at least 50 characters.")

import streamlit as st
import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
import os

# -------------------------------
# Download stopwords (safe)
# -------------------------------
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# -------------------------------
# Text cleaning function
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# -------------------------------
# Load model & vectorizer
# -------------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("olaNB.pkl", "rb"))
    tfidf = pickle.load(open("tfidf.pkl", "rb"))
    return model, tfidf

model, tfidf = load_model()

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🚕 OLA Ride Review – Sentiment Analysis")
st.write("Predicts **Positive / Neutral / Negative** sentiment from customer reviews")

st.markdown("---")

user_input = st.text_area(
    "✍️ Enter a customer review:",
    placeholder="Driver was polite and ride was smooth..."
)

if st.button("🔍 Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review")
    else:
        cleaned = clean_text(user_input)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "Positive":
            st.success(f"😊 Sentiment: {prediction}")
        elif prediction == "Neutral":
            st.info(f"😐 Sentiment: {prediction}")
        else:
            st.error(f"😠 Sentiment: {prediction}")

st.markdown("---")
st.caption("TF-IDF + Naive Bayes | NLP Sentiment Analysis Project")

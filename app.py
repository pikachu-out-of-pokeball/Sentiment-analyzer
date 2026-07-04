import streamlit as st
import joblib

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")

@st.cache_resource
def load_artifacts():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Make sure 'sentiment_model.pkl' and 'vectorizer.pkl' are in the same folder as app.py.")
    st.stop()

st.title("💬 Sentiment Analyzer")
st.markdown("Type a movie review, tweet, or any text below and I'll predict whether it's positive or negative.")

text_input = st.text_area("Your text:", height=150, placeholder="e.g. This movie was absolutely fantastic, I loved every minute of it!")

if st.button("Analyze Sentiment"):
    if not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        vec = vectorizer.transform([text_input])
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        confidence = max(proba) * 100

        if prediction == "pos":
            st.success(f"😊 Positive  (confidence: {confidence:.1f}%)")
        else:
            st.error(f"😞 Negative  (confidence: {confidence:.1f}%)")
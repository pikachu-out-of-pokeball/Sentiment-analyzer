# 💬 Sentiment Analyzer

A web app that predicts whether a piece of text (movie review, tweet, etc.) is positive or negative, trained on real movie review data using TF-IDF + Logistic Regression.

## How it works
- **Dataset:** NLTK's movie_reviews corpus (2,000 labeled movie reviews)
- **Model:** TF-IDF + Logistic Regression, ~81% accuracy

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

🔗 **Live App:** [Click here to open](https://sentiment-analyzer-zacpgqhkjuygnqjxmlfv6q.streamlit.app/)
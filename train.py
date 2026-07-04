import nltk
import random
import joblib
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Download the dataset (only happens once, cached after that)
nltk.download('movie_reviews')

# Load reviews and labels
documents = []
labels = []

for category in movie_reviews.categories():  # 'pos' and 'neg'
    for fileid in movie_reviews.fileids(category):
        text = movie_reviews.raw(fileid)
        documents.append(text)
        labels.append(category)

# Shuffle so pos/neg aren't grouped together
combined = list(zip(documents, labels))
random.seed(42)
random.shuffle(combined)
documents, labels = zip(*combined)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    documents, labels, test_size=0.2, random_state=42
)

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2)
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# Save both the model and the vectorizer (you need both to predict later)
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Saved sentiment_model.pkl and vectorizer.pkl")
# predict.py

import os
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download stopwords if not already
nltk.download('stopwords')

# Base directories
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = BASE_DIR

# Load vectorizer & best model (MNB)
vectorizer = pickle.load(open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb"))
model = pickle.load(open(os.path.join(MODEL_DIR, "MNB.pkl"), "rb"))

# Preprocessing function
def preprocess_text(message):
    ps = PorterStemmer()
    message = re.sub('[^a-zA-Z]', ' ', message)
    message = message.lower()
    message = message.split()
    message = [ps.stem(word) for word in message if word not in stopwords.words('english')]
    return ' '.join(message)

# Prediction function
def predict_message(message):
    processed_msg = preprocess_text(message)
    vector = vectorizer.transform([processed_msg]).toarray()
    prediction = model.predict(vector)[0]
    return "Spam" if prediction == 1 else "Not Spam"

# Test with your own message
if __name__ == "__main__":
    msg = input("Enter your message: ")
    result = predict_message(msg)
    print(f"Prediction: {result}")

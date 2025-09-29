import streamlit as st
import joblib
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ------------------ NLTK setup ------------------
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

MODEL_PATH = "models/lr_tfidf_pipeline.joblib"

@st.cache_resource
def load_model(path=MODEL_PATH):
    return joblib.load(path)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if tok not in stop_words and len(tok) > 2]
    return " ".join(tokens)

# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detection")
st.write("Paste a news headline or article and the model will predict whether it's **Real** or **Fake**.")

# Input fields
source_input = st.text_input("Source (optional, e.g., BBC, NYTimes)")
text_input = st.text_area("News text", height=200)

if st.button("Predict"):
    if not text_input.strip():
        st.warning("Please enter some text.")
    else:
        model_data = load_model()
        text_transformer = model_data['text_transformer']
        scaler = model_data['scaler']
        source_encoder = model_data['source_encoder']
        clf = model_data['classifier']

        # ------------------ Prepare text features ------------------
        cleaned = clean_text(text_input)
        text_tfidf = text_transformer.transform([cleaned]).toarray()

        # ------------------ Prepare numeric meta features ------------------
        text_len = len(text_input)
        num_exclam = text_input.count('!')
        num_punct = len(re.findall(r'[^\w\s]', text_input))
        meta_numeric = np.array([[text_len, num_exclam, num_punct]])

        # ------------------ Prepare source feature ------------------
        if source_input.strip():
            source_feat = source_encoder.transform([[source_input.strip()]])
        else:
            source_feat = source_encoder.transform([['unknown']])

        # ------------------ Combine meta features ------------------
        meta_combined = np.hstack([meta_numeric, source_feat])
        meta_scaled = scaler.transform(meta_combined)

        # ------------------ Combine text + meta for prediction ------------------
        X_combined = np.hstack([text_tfidf, meta_scaled])

        # ------------------ Predict ------------------
        y_prob = clf.predict_proba(X_combined)[0, 1]
        y_pred = int(y_prob > 0.6)  # CUSTOM_THRESHOLD used in training

        st.write("**Prediction:**", "REAL ✅" if y_pred == 1 else "FAKE ❌")
        st.write(f"Confidence — Real: {y_prob:.3f}, Fake: {1 - y_prob:.3f}")

st.markdown("---")
st.markdown("**Notes:** This is a proof-of-concept classifier based on TF-IDF + Logistic Regression. For production, use a balanced, up-to-date dataset and consider fine-tuning transformer models (BERT/RoBERTa).")

# train.py
import os
import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ------------------ NLTK Downloads ------------------
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# ------------------ Config ------------------
DATA_PATH = r"C:\Users\ddpal\OneDrive\Desktop\Realfake\data\combined_news.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_PATH = "models/lr_tfidf_pipeline.joblib"
CUSTOM_THRESHOLD = 0.6  # Threshold for predicting Real
# ---------------------------------------------------

# ------------------ Text Cleaning ------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # remove URLs
    text = re.sub(r'[^a-z\s]', ' ', text)  # keep letters and spaces
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if tok not in stop_words and len(tok) > 2]
    return " ".join(tokens)

# ------------------ Meta Features ------------------
def meta_features(df):
    """
    Add numeric features to help reduce false positives:
    - text length
    - number of exclamation marks
    - number of punctuation marks
    """
    df['text_length'] = df['content'].apply(len)
    df['num_exclamations'] = df['content'].str.count('!')
    df['num_punctuations'] = df['content'].str.count(r'[^\w\s]')
    return df[['text_length', 'num_exclamations', 'num_punctuations']]

# ------------------ Load Data ------------------
def load_data(path):
    df = pd.read_csv(path)

    if 'label' not in df.columns:
        raise ValueError("No 'label' column found. Ensure your CSV has 'label' (0=Fake, 1=Real).")

    # Combine title + text ONLY
    df['content'] = df['title'].fillna('') + '. ' + df['text'].fillna('')

    # Ensure source column exists
    if 'source' not in df.columns:
        df['source'] = 'unknown'
    else:
        df['source'] = df['source'].fillna('unknown')

    # Drop rows with missing content or label
    df = df.dropna(subset=['content', 'label'])

    return df[['content', 'label', 'source']]

# ------------------ Main Training ------------------
def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Dataset size after cleaning: {len(df)}")

    print("Cleaning text...")
    df['clean'] = df['content'].apply(clean_text)

    # ------------------ Meta Features ------------------
    meta_feats = meta_features(df)  # numeric meta features

    # ------------------ Encode Source ------------------
    
    source_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    source_features = source_encoder.fit_transform(df[['source']])

    # Combine numeric meta + source one-hot
    X_meta = np.hstack([meta_feats.values, source_features])
    y = df['label'].astype(int).values
    X_text = df['clean'].values

    # ------------------ Train/Test Split ------------------
    X_train_text, X_test_text, X_train_meta, X_test_meta, y_train, y_test = train_test_split(
        X_text, X_meta, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # ------------------ TF-IDF for text ------------------
    text_transformer = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X_train_text_tfidf = text_transformer.fit_transform(X_train_text)
    X_test_text_tfidf = text_transformer.transform(X_test_text)

    # Standardize meta features
    scaler = StandardScaler()
    X_train_meta_scaled = scaler.fit_transform(X_train_meta)
    X_test_meta_scaled = scaler.transform(X_test_meta)

    # Combine text + meta
    X_train_combined = np.hstack([X_train_text_tfidf.toarray(), X_train_meta_scaled])
    X_test_combined = np.hstack([X_test_text_tfidf.toarray(), X_test_meta_scaled])

    # ------------------ Logistic Regression ------------------
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)
    print("Training model...")
    clf.fit(X_train_combined, y_train)

    # ------------------ Evaluate ------------------
    y_prob = clf.predict_proba(X_test_combined)[:, 1]
    y_pred = (y_prob > CUSTOM_THRESHOLD).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\nThreshold used: {CUSTOM_THRESHOLD}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # ------------------ Save Model ------------------
    print(f"Saving model pipeline to {MODEL_PATH} ...")
    joblib.dump({
        'text_transformer': text_transformer,
        'scaler': scaler,
        'source_encoder': source_encoder,
        'classifier': clf
    }, MODEL_PATH)
    print("Done.")

if __name__ == "__main__":
    main()

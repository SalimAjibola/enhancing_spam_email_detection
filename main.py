# =====================================================
# SPAM EMAIL DETECTION USING HYBRID MACHINE LEARNING MODELS
# Author: Olatunji Ajibola
# =====================================================
# Requirements:
# pandas, numpy, scikit-learn, xgboost, tensorflow, nltk, beautifulsoup4, matplotlib, seaborn
# =====================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import nltk

# Download stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words('english'))

# =====================================================
# TEXT PREPROCESSING FUNCTIONS
# =====================================================

def clean_html(text):
    """Remove HTML tags."""
    return BeautifulSoup(text, "html.parser").get_text(separator=" ")

def preprocess_text(text):
    """Clean and tokenize text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = clean_html(text)
    text = re.sub(r'http\S+|www\.\S+', ' <URL> ', text)
    text = re.sub(r'\S+@\S+', ' <EMAIL> ', text)
    text = re.sub(r'\d+', ' <NUM> ', text)
    text = re.sub(r'[^a-z0-9<> ]+', ' ', text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def extract_simple_meta(email_text):
    """Extract simple meta features from the email text."""
    text = str(email_text)
    features = {}
    features['len_chars'] = len(text)
    features['len_words'] = len(text.split())
    features['num_urls'] = len(re.findall(r'http\S+|www\.\S+', text))
    features['num_caps'] = sum(1 for c in text if c.isupper())
    features['caps_ratio'] = features['num_caps'] / (features['len_chars']+1)
    features['num_exclaims'] = text.count('!')
    features['num_dollars'] = text.count('$')
    features['has_html_tags'] = int(bool(re.search(r'<[^>]+>', text)))
    return features


# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv('data/spam_ham_dataset.csv')
df['text_clean'] = df['text'].apply(preprocess_text)
meta_features = df['text'].apply(lambda t: pd.Series(extract_simple_meta(t)))
df = pd.concat([df, meta_features], axis=1)

# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

X_text = df['text_clean'].values
X_meta = df[['len_chars','len_words','num_urls','num_caps','caps_ratio',
             'num_exclaims','num_dollars','has_html_tags']].fillna(0).values
y = df['label_num'].values

X_text_train, X_text_test, X_meta_train, X_meta_test, y_train, y_test = train_test_split(
    X_text, X_meta, y, test_size=0.2, stratify=y, random_state=42
)

# =====================================================
# MODEL 1: XGBOOST CLASSIFIER
# =====================================================

from scipy.sparse import hstack
tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=40000, analyzer='word')
X_tfidf_train = tfidf.fit_transform(X_text_train)
X_tfidf_test = tfidf.transform(X_text_test)

X_train_xgb = hstack([X_tfidf_train, X_meta_train])
X_test_xgb = hstack([X_tfidf_test, X_meta_test])

xgb_clf = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

xgb_clf.fit(X_train_xgb, y_train, eval_set=[(X_test_xgb, y_test)], verbose=10)
y_pred = xgb_clf.predict(X_test_xgb)

print("\n================== XGBoost Results ==================")
print(classification_report(y_test, y_pred, digits=4))

# =====================================================
# MODEL 2: CNN–BiLSTM HYBRID DEEP LEARNING MODEL
# =====================================================

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_WORDS = 40000
MAX_LEN = 200
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_text_train)
seq_train = tokenizer.texts_to_sequences(X_text_train)
seq_test = tokenizer.texts_to_sequences(X_text_test)
X_seq_train = pad_sequences(seq_train, maxlen=MAX_LEN)
X_seq_test = pad_sequences(seq_test, maxlen=MAX_LEN)

scaler = StandardScaler()
X_meta_train_scaled = scaler.fit_transform(X_meta_train)
X_meta_test_scaled = scaler.transform(X_meta_test)

embedding_dim = 128
input_text = layers.Input(shape=(MAX_LEN,), name='text_input')
x = layers.Embedding(input_dim=MAX_WORDS, output_dim=embedding_dim)(input_text)
x = layers.Conv1D(filters=128, kernel_size=5, padding='same', activation='relu')(x)
x = layers.MaxPooling1D(pool_size=2)(x)
x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
x = layers.Dense(64, activation='relu')(x)

input_meta = layers.Input(shape=(X_meta_train_scaled.shape[1],), name='meta_input')
m = layers.Dense(32, activation='relu')(input_meta)

concat = layers.concatenate([x, m])
out = layers.Dense(32, activation='relu')(concat)
out = layers.Dropout(0.3)(out)
output = layers.Dense(1, activation='sigmoid')(out)

model = models.Model(inputs=[input_text, input_meta], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['AUC'])
model.summary()

es = callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
model.fit(
    {'text_input': X_seq_train, 'meta_input': X_meta_train_scaled},
    y_train,
    validation_data=({'text_input': X_seq_test, 'meta_input': X_meta_test_scaled}, y_test),
    batch_size=64,
    epochs=15,
    callbacks=[es],
    verbose=2
)

y_prob = model.predict({'text_input': X_seq_test, 'meta_input': X_meta_test_scaled}).ravel()
y_pred_dl = (y_prob >= 0.5).astype(int)

print("\n================== CNN–BiLSTM Results ==================")
print(classification_report(y_test, y_pred_dl, digits=4))

# =====================================================
# VISUALIZATION SECTION
# =====================================================

os.makedirs("results", exist_ok=True)

# Confusion Matrix - XGBoost
cm_xgb = confusion_matrix(y_test, y_pred)
acc_xgb = accuracy_score(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f"Confusion Matrix - XGBoost (Accuracy: {acc_xgb:.2%})", fontsize=13)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_matrix_xgb.png", bbox_inches='tight')
plt.show()

# Confusion Matrix - CNN–BiLSTM
cm_dl = confusion_matrix(y_test, y_pred_dl)
acc_dl = accuracy_score(y_test, y_pred_dl)
plt.figure(figsize=(6,5))
sns.heatmap(cm_dl, annot=True, fmt='d', cmap='Greens', cbar=False)
plt.title(f"Confusion Matrix - CNN–BiLSTM (Accuracy: {acc_dl:.2%})", fontsize=13)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_matrix_cnn_bilstm.png", bbox_inches='tight')
plt.show()

# Model Comparison
plt.figure(figsize=(5,4))
plt.bar(['XGBoost', 'CNN–BiLSTM'], [acc_xgb, acc_dl], color=['skyblue', 'lightgreen'])
plt.title("Model Accuracy Comparison", fontsize=13)
plt.ylabel("Accuracy")
plt.ylim(0.9, 1.0)
for i, v in enumerate([acc_xgb, acc_dl]):
    plt.text(i, v + 0.002, f"{v:.2%}", ha='center', fontsize=11)
plt.savefig("results/model_accuracy_comparison.png", bbox_inches='tight')
plt.show()

print("\n✅ All results and visualizations have been saved in the 'results/' folder.")

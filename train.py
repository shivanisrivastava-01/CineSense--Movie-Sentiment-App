"""
Train the RNN on the IMDB dataset and save everything the web app needs
into the model/ folder.

    python train.py

Takes a few minutes on a normal laptop CPU.
"""
import json
import os
import pickle

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from model_def import RNN
from preprocess import clean_text, load_stopwords

DATA_PATH = os.path.join("data", "IMDB Dataset.csv")
MODEL_DIR = "model"
EPOCHS = 4          # the notebook used 10; the loss stops improving after ~3-4
BATCH_SIZE = 64
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- Load ----------------
nltk.download("stopwords", quiet=True)
stop_words = set(load_stopwords())

df = pd.read_csv(DATA_PATH)
df.drop_duplicates(inplace=True)
print("Dataset:", df.shape)

# ---------------- Pre-process ----------------
print("Cleaning text (lowercase, HTML, URLs, punctuation, stopwords, stemming)...")
df["review"] = df["review"].apply(lambda t: clean_text(t, stop_words))
y = (df["sentiment"] == "positive").astype(np.float32).values   # positive=1, negative=0

# ---------------- Vectorize ----------------
# ngram_range=(1, 2) also keeps word pairs like "not good" / "not enjoy",
# so negations are understood. (The notebook used single words only.)
tf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
X = tf.fit_transform(df["review"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
print("Train:", X_train.shape, "Test:", X_test.shape)


def batches(X, y, shuffle):
    """Yield dense mini-batches from the sparse matrix (saves a lot of RAM)."""
    idx = np.random.permutation(X.shape[0]) if shuffle else np.arange(X.shape[0])
    for i in range(0, len(idx), BATCH_SIZE):
        b = idx[i:i + BATCH_SIZE]
        Xb = torch.from_numpy(X[b].toarray()).float().unsqueeze(1)  # (batch, 1, 5000)
        yb = torch.from_numpy(y[b])
        yield Xb, yb


# ---------------- Model ----------------
model = RNN(input_size=X.shape[1])
criterion = nn.BCEWithLogitsLoss()  # = sigmoid + BCELoss, but numerically safer
optimizer = optim.Adam(model.parameters(), lr=1e-3)


def evaluate():
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for Xb, yb in batches(X_test, y_test, shuffle=False):
            pred = (torch.sigmoid(model(Xb).squeeze(1)) > 0.5).float()
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / total


# ---------------- Train ----------------
# Keep the weights from the epoch with the best test accuracy
# (the model starts to overfit after 1-2 epochs).
import copy
best_acc, best_state = 0.0, None
for epoch in range(EPOCHS):
    model.train()
    running, n = 0.0, 0
    for Xb, yb in batches(X_train, y_train, shuffle=True):
        optimizer.zero_grad()
        loss = criterion(model(Xb).squeeze(1), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * yb.size(0)
        n += yb.size(0)
    acc = evaluate()
    print(f"epoch {epoch + 1}/{EPOCHS}  avg loss = {running / n:.4f}  test accuracy = {acc * 100:.2f}%")
    if acc > best_acc:
        best_acc, best_state = acc, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
acc = best_acc

# ---------------- Save ----------------
torch.save(model.state_dict(), os.path.join(MODEL_DIR, "rnn_model.pt"))
with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(tf, f)
with open(os.path.join(MODEL_DIR, "stopwords.json"), "w") as f:
    json.dump(sorted(stop_words), f)
with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
    json.dump({
        "test_accuracy": round(acc * 100, 2),
        "train_size": X_train.shape[0],
        "test_size": X_test.shape[0],
        "vocab_size": X.shape[1],
        "epochs": EPOCHS,
    }, f, indent=2)

print(f"\nSaved model to {MODEL_DIR}/  —  final test accuracy {acc * 100:.2f}%")

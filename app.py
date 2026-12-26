"""
Flask backend — loads the trained RNN once and serves predictions.

    python app.py      ->  open http://127.0.0.1:5000
"""
import json
import os
import pickle

import torch
from flask import Flask, jsonify, render_template, request

from model_def import RNN
from preprocess import NEGATIONS as NEGATION_CONTEXT, clean_text

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# ---------- load artifacts once at start-up ----------
with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)
with open(os.path.join(MODEL_DIR, "stopwords.json")) as f:
    STOP_WORDS = set(json.load(f))
with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)

model = RNN(input_size=len(vectorizer.vocabulary_))
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "rnn_model.pt"), map_location="cpu"))
model.eval()

app = Flask(__name__)


def scores(cleaned_texts):
    """Run cleaned texts through TF-IDF + RNN -> raw scores (logits).
    score > 0 means positive; sigmoid(score) = P(positive)."""
    X = torch.from_numpy(vectorizer.transform(cleaned_texts).toarray()).float().unsqueeze(1)
    with torch.no_grad():
        return model(X).squeeze(1)


def key_words(cleaned, base_score, top_n=5):
    """Which words pushed the prediction? Remove each word once and see how the
    model's score changes (all variants scored in a single batch)."""
    tokens = cleaned.split()
    vocab = vectorizer.vocabulary_
    unique = [w for w in dict.fromkeys(tokens) if w in vocab or w in NEGATION_CONTEXT][:150]
    if not unique:
        return [], []
    variants = [" ".join(t for t in tokens if t != w) for w in unique]
    new_scores = scores(variants).tolist()
    impact = sorted(zip(unique, (base_score - s for s in new_scores)), key=lambda x: x[1])
    pos = [{"word": w, "impact": round(d, 3)} for w, d in reversed(impact) if d > 0.05][:top_n]
    neg = [{"word": w, "impact": round(-d, 3)} for w, d in impact if d < -0.05][:top_n]
    return pos, neg


@app.route("/")
def home():
    return render_template("index.html", metrics=METRICS)


@app.route("/predict", methods=["POST"])
def predict():
    review = (request.get_json(silent=True) or {}).get("review", "").strip()
    if len(review.split()) < 3:
        return jsonify(error="Please write at least a few words of review."), 400

    cleaned = clean_text(review, STOP_WORDS)
    if not cleaned:
        return jsonify(error="Couldn't find any meaningful words in that review."), 400

    score = scores([cleaned])[0]
    prob = torch.sigmoid(score).item()
    pos_words, neg_words = key_words(cleaned, score.item())
    label = "positive" if prob >= 0.5 else "negative"
    return jsonify(
        sentiment=label,
        confidence=round((prob if label == "positive" else 1 - prob) * 100, 1),
        positive_probability=round(prob * 100, 1),
        positive_words=pos_words,
        negative_words=neg_words,
        cleaned_text=cleaned,
    )


if __name__ == "__main__":
    app.run(debug=True)

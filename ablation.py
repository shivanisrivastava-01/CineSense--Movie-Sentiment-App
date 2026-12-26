"""
Ablation study for CineSense.

Starts from the original notebook's setup and switches ONE change on at a time,
so each row shows what that single change was worth.

Everything else is held constant: same data, same train/test split, same seed,
same number of epochs, same RNN.

    python ablation.py

Takes roughly 15-25 minutes on a laptop CPU. Writes ablation_results.md.
"""
import copy
import json
import re
import time

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from model_def import RNN

DATA_PATH = "data/IMDB Dataset.csv"
EPOCHS = 4
BATCH_SIZE = 64
SEED = 42

NEGATIONS = {
    "no", "nor", "not", "never", "don", "dont", "didn", "didnt", "doesn", "doesnt",
    "isn", "isnt", "wasn", "wasnt", "weren", "werent", "aren", "arent", "couldn",
    "couldnt", "wouldn", "wouldnt", "shouldn", "shouldnt", "won", "wont", "hadn",
    "hadnt", "hasn", "hasnt", "haven", "havent", "mustn", "mustnt", "needn", "neednt",
    "ain", "mightn", "shan",
}

nltk.download("stopwords", quiet=True)
ALL_STOPWORDS = {w.replace("'", "") for w in stopwords.words("english")}
ps = PorterStemmer()


# ---------------- the four pre-processing variants ----------------

def clean(text, html_first, whole_word_stopwords, keep_negations):
    """One cleaning function, with the three pre-processing fixes as switches."""
    text = text.lower()

    if html_first:
        text = re.sub(r"<.*?>", " ", text)          # FIXED: strip <br /> before punctuation
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = text.replace("'", "")
        text = re.sub(r"[^a-z0-9\s]", " ", text)
    else:
        text = re.sub(r"http\S+", "", text)          # NOTEBOOK ORDER
        text = re.sub(r"[^A-Za-z0-9\s]", "", text)   # punctuation first...
        text = re.sub(r"<.*?>", "", text)            # ...so "<br />" is already the word "br"

    stop = ALL_STOPWORDS - NEGATIONS if keep_negations else ALL_STOPWORDS

    if whole_word_stopwords:
        tokens = [t for t in text.split() if t not in stop]   # FIXED
    else:
        # NOTEBOOK BUG: str.replace also eats letters inside other words
        # ("wonderful" -> "wderful", "money" -> "mey")
        for word in text.split():
            if word in stop:
                text = text.replace(word, "")
        tokens = text.split()

    return " ".join(ps.stem(t) for t in tokens)


# ---------------- training ----------------

def batches(X, y, shuffle, rng):
    idx = rng.permutation(X.shape[0]) if shuffle else np.arange(X.shape[0])
    for i in range(0, len(idx), BATCH_SIZE):
        b = idx[i:i + BATCH_SIZE]
        yield (torch.from_numpy(X[b].toarray()).float().unsqueeze(1),
               torch.from_numpy(y[b]))


def run(name, texts, y, ngram, max_features):
    """Train once. Returns accuracy at the LAST epoch and at the BEST epoch."""
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)

    tf = TfidfVectorizer(max_features=max_features, ngram_range=ngram,
                         min_df=3, sublinear_tf=True)
    X = tf.fit_transform(texts)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    model = RNN(input_size=X.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    def evaluate():
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in batches(X_te, y_te, False, rng):
                pred = (torch.sigmoid(model(Xb).squeeze(1)) > 0.5).float()
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        return correct / total * 100

    best = last = 0.0
    for epoch in range(EPOCHS):
        model.train()
        for Xb, yb in batches(X_tr, y_tr, True, rng):
            optimizer.zero_grad()
            criterion(model(Xb).squeeze(1), yb).backward()
            optimizer.step()
        last = evaluate()
        best = max(best, last)
        print(f"    epoch {epoch + 1}/{EPOCHS}  test accuracy = {last:.2f}%", flush=True)

    print(f"  -> {name}: last epoch {last:.2f}%, best epoch {best:.2f}%", flush=True)
    return last, best, X.shape[1]


# ---------------- main ----------------

if __name__ == "__main__":
    t0 = time.time()
    df = pd.read_csv(DATA_PATH)
    df.drop_duplicates(inplace=True)        # BEFORE cleaning, so every config sees the same rows
    y = (df["sentiment"] == "positive").astype(np.float32).values
    print(f"Dataset: {df.shape[0]} reviews after de-duplication\n")

    # cache each cleaning variant once (stemming is the slow part)
    print("Cleaning text, 4 variants...")
    variants = {}
    for key, (hf, ww, kn) in {
        "notebook":  (False, False, False),
        "html":      (True,  False, False),
        "wholeword": (True,  True,  False),
        "negations": (True,  True,  True),
    }.items():
        t = time.time()
        variants[key] = df["review"].apply(lambda s: clean(s, hf, ww, kn)).tolist()
        print(f"  {key}: {time.time() - t:.0f}s")
    print()

    configs = [
        ("A. Notebook baseline",            "notebook",  (1, 1),  5000),
        ("B. + HTML stripped first",        "html",      (1, 1),  5000),
        ("C. + whole-word stopwords",       "wholeword", (1, 1),  5000),
        ("D. + negations kept",             "negations", (1, 1),  5000),
        ("E. + bigrams, 10k features",      "negations", (1, 2), 10000),
    ]

    results = []
    for label, key, ngram, maxf in configs:
        print(f"{label}")
        last, best, nfeat = run(label, variants[key], y, ngram, maxf)
        results.append({"config": label, "last_epoch": round(last, 2),
                        "best_epoch": round(best, 2), "features": nfeat})
        print()

    # ---------------- report ----------------
    lines = ["| Configuration | Features | Last epoch | Best epoch | Gain vs previous |",
             "|---|---|---|---|---|"]
    prev = None
    for r in results:
        gain = "—" if prev is None else f"{r['best_epoch'] - prev:+.2f}"
        lines.append(f"| {r['config']} | {r['features']:,} | {r['last_epoch']:.2f}% "
                     f"| {r['best_epoch']:.2f}% | {gain} |")
        prev = r["best_epoch"]

    total = results[-1]["best_epoch"] - results[0]["best_epoch"]
    best_epoch_worth = results[-1]["best_epoch"] - results[-1]["last_epoch"]

    table = "\n".join(lines)
    report = f"""## Ablation study

Each row adds **one** change to the row above it. Everything else is identical:
same {df.shape[0]:,} reviews, same 80/20 split, same seed ({SEED}), same {EPOCHS} epochs,
same RNN (128 hidden units, 1 layer).

{table}

Total improvement over the notebook baseline: **{total:+.2f} points**.
Keeping the best epoch instead of the last is worth a further **{best_epoch_worth:+.2f} points**
on the final configuration.

**Caveat:** one seed per configuration, so differences smaller than about a point
are within run-to-run noise and should not be read as real.
"""
    with open("ablation_results.md", "w", encoding="utf-8") as f:
        f.write(report)
    with open("ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(report)
    print(f"Total time: {(time.time() - t0) / 60:.1f} minutes")
    print("Written to ablation_results.md and ablation_results.json")

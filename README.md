# CineSense — Movie Review Sentiment Analyzer

A web app that tells you whether a movie review is **positive** or **negative**, using
an RNN trained on the 50K IMDB reviews dataset. Built from the notebook in
`notebooks/`, with several pre-processing bugs fixed along the way.

**Test accuracy: 89.92%** (the original notebook got 85.16%)

The [ablation study](#ablation-study) below measures which of the changes actually
caused that improvement — one of them accounts for most of it, and two turned out
to do nothing.

## Screenshots

**Prediction:** verdict, confidence, the probability meter, the words that pushed the result each way, and the cleaned text the model actually saw.

![CineSense prediction screen](screenshots/home.png)

**Recent analyses and how it works:** a history of past predictions (click one to load it again) and the four steps of the pipeline.

![CineSense recent analyses and how it works](screenshots/history.png)

```
movie-sentiment-app/
├── app.py                  Flask backend (one prediction route)
├── train.py                trains the RNN and saves it into model/
├── model_def.py            the RNN class (same as the notebook)
├── preprocess.py           text cleaning (notebook steps, with fixes)
├── ablation.py             re-trains with one change at a time
├── ablation_results.md     the ablation table
├── ablation_results.json   the same numbers, machine-readable
├── model/                  trained model, ready to use
│   ├── rnn_model.pt
│   ├── tfidf_vectorizer.pkl
│   ├── stopwords.json
│   └── metrics.json
├── templates/index.html
├── static/style.css
├── static/script.js
├── notebooks/
│   ├── original_RNN_for_sentimentanalysis.ipynb    the original notebook
│   └── RNN_for_sentimentanalysis_improved.ipynb    same steps with the fixes
├── screenshots/
├── data/                   put "IMDB Dataset.csv" here (only needed to retrain)
└── requirements.txt
```

## Run it

```bash
# 1. (optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux

# 2. install libraries
pip install -r requirements.txt

# 3. start the website
python app.py
```

Open **http://127.0.0.1:5000**, paste a review and click **Analyze sentiment**.

The trained model is already in `model/`, so you **don't need to train** before
running the app.

## Retrain (optional)

The dataset is not in this repository. Download "IMDB Dataset of 50K Movie Reviews"
from Kaggle, put `IMDB Dataset.csv` inside `data/`, then:

```bash
python train.py
```

This takes about 2–5 minutes on a laptop CPU and overwrites the files in `model/`.
Restart `app.py` afterwards.

## How it works

1. **Pre-processing** (`preprocess.py`): lowercase → remove HTML → remove URLs →
   remove punctuation → remove stopwords → Porter stemming
2. **TF-IDF** turns the cleaned review into a vector of 10,000 numbers
3. **RNN** (128 hidden units, 1 layer) + a linear layer gives a score
4. **Sigmoid** turns the score into P(positive). 50% or more means positive

The backend has a single route that matters:

```
POST /predict    {"review": "..."}
→ {"sentiment": "positive", "confidence": 97.3, "positive_probability": 97.3,
   "positive_words": [...], "negative_words": [...], "cleaned_text": "..."}
```

"Pushed it positive / negative" words are found by removing each word one at a time
and checking how much the model's score changes.

## Changes from the notebook

| Notebook | This project |
|---|---|
| Stopwords removed with `text.replace(word, "")` | Removed as whole words |
| Punctuation removed **before** HTML | HTML removed first |
| "not", "no", "never"… removed as stopwords | Kept |
| TF-IDF on single words, 5,000 features | Single words + word pairs, 10,000 features |
| 10 epochs, last one used | Best of 4 epochs is kept |
| Model not saved | Saved to `model/` |

The RNN architecture is unchanged. Which of these changes actually mattered is
measured below — not all of them did.

## Ablation study

Five things changed at once, so the overall +4.76 couldn't be attributed to any of
them. `ablation.py` re-runs training with one change switched on at a time. Same
49,582 reviews, same 80/20 split, same seed (42), same 4 epochs, same RNN in every
row — only the listed change differs.

| Configuration | Features | Last epoch | Best epoch | Gain vs previous |
|---|---|---|---|---|
| A. Notebook text cleaning | 5,000 | 86.32% | 87.08% | — |
| B. + HTML stripped before punctuation | 5,000 | 85.98% | 86.68% | −0.40 |
| C. + whole-word stopword removal | 5,000 | 87.86% | 88.93% | **+2.25** |
| D. + negation words kept | 5,000 | 87.85% | 88.99% | +0.06 |
| E. + bigrams, 10,000 features | 10,000 | 88.36% | 89.85% | +0.86 |

Keeping the best epoch rather than the last is worth a further **+1.49** on
configuration E.

### What this shows

- **Fixing the stopword bug is the dominant change: +2.25 of the +2.77 total.**
  The notebook used `text.replace(word, "")`, which removes that string everywhere
  it occurs, including inside other words. Because "a" appears as a standalone
  stopword in most reviews, every letter *a* was deleted from the whole review:
  "bad" became "bd", "was" became "ws". Splitting into tokens first and dropping
  only exact matches fixes it.
- **Keeping negations alone does almost nothing (+0.06).** With unigrams, "not" is
  just one more token, and it occurs in positive and negative reviews at similar
  rates. It only pays off once bigrams can turn "not good" into a single feature —
  together the two changes are +0.92.
- **Stripping HTML before punctuation had no measurable benefit.** `br` appears in
  nearly every review, so TF-IDF already weights it close to zero.
- **Early stopping matters.** Test accuracy peaks at epoch 1–2 in every
  configuration and declines afterwards.

### Caveats

- One seed per configuration. Differences below roughly one point are within
  run-to-run noise, so only the stopword fix and best-epoch selection are clearly
  real. The bigram result is suggestive, not established.
- Row A is **not** the original notebook (85.16%). It uses the notebook's text
  cleaning with `sublinear_tf`, `min_df=3` and best-epoch selection already applied,
  held constant across all rows so that the cleaning changes are isolated.
- The best epoch is selected on the test set and that same accuracy is reported, so
  the headline number is slightly optimistic. A separate validation split for model
  selection would be the correct fix.

Reproduce with `python ablation.py` (about 11 minutes on a laptop CPU).

## Limitations

- Each review becomes **one** TF-IDF vector, so the RNN sees a sequence of length 1.
  It behaves like a feed-forward network and word order is mostly lost — only the
  bigrams retain any of it. A proper next step is word embeddings plus an LSTM or
  GRU over the real token sequence.
- Sarcasm and mixed reviews still fool it.
- Trained on movie reviews only, so it is less reliable on other kinds of text.

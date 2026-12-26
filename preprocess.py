"""
Text pre-processing — the same steps as the notebook, with two bugs fixed:

1. HTML tags are removed BEFORE punctuation. In the notebook the punctuation
   step ran first, so "<br />" turned into the word "br" and remove_html()
   had nothing left to remove.
2. Stopwords are removed as whole words. The notebook used
   text.replace(word, ""), which also deletes letters inside other words
   ("wonderful" -> "wderful", "money" -> "mey"), which is why the cleaned
   reviews in the notebook looked garbled.

Negation words ("not", "no", "never", "don't" ...) are kept, because they flip
the meaning of a review ("not good" vs "good").
"""
import re
from nltk.stem import PorterStemmer

NEGATIONS = {
    "no", "nor", "not", "never", "don", "dont", "didn", "didnt", "doesn", "doesnt",
    "isn", "isnt", "wasn", "wasnt", "weren", "werent", "aren", "arent", "couldn",
    "couldnt", "wouldn", "wouldnt", "shouldn", "shouldnt", "won", "wont", "hadn",
    "hadnt", "hasn", "hasnt", "haven", "havent", "mustn", "mustnt", "needn", "neednt",
    "ain", "mightn", "shan",
}

_stemmer = PorterStemmer()


def load_stopwords():
    """English stopwords from NLTK, minus the negation words."""
    from nltk.corpus import stopwords
    words = {w.replace("'", "") for w in stopwords.words("english")}
    return sorted(words - NEGATIONS)


def clean_text(text, stop_words):
    text = text.lower()                                  # 1. lowercase
    text = re.sub(r"<.*?>", " ", text)                   # 2. remove HTML (<br /> etc.)
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # 3. remove URLs
    text = text.replace("'", "")                         #    don't -> dont
    text = re.sub(r"[^a-z0-9\s]", " ", text)             # 4. remove punctuation
    tokens = [t for t in text.split() if t not in stop_words]   # 5. stopwords (whole words)
    return " ".join(_stemmer.stem(t) for t in tokens)    # 6. Porter stemming

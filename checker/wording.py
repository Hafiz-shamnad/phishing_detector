"""The machine learning model: how much each word makes an email look like phishing.

The model is TF-IDF with logistic regression, trained by training/training.py. It is kept as plain
numbers rather than a pickle file, because loading a pickle can run code.
"""
import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

WORD = re.compile(r'\b\w\w+\b')


@lru_cache(maxsize=1)
def load_model():
    with gzip.open(Path(__file__).with_name('model.json.gz'), 'rt', encoding='utf-8') as file:
        data = json.load(file)
    return data['start'], {word: (idf, weight) for word, idf, weight in zip(data['words'], data['idf'], data['weights'])}


def read_wording(text):
    """(log-odds of phishing, [(start, end, effect) for each word]). Effects add up to the result."""
    start, model = load_model()
    found = [(m.start(), m.end(), m.group().lower()) for m in WORD.finditer(text)]
    counts = Counter(word for _, _, word in found if word in model)
    length = math.sqrt(sum((n * model[word][0]) ** 2 for word, n in counts.items())) or 1
    effect = {word: model[word][0] * model[word][1] / length for word in counts}
    words = [(a, b, effect.get(word, 0.0)) for a, b, word in found]
    return start + sum(e for _, _, e in words), words

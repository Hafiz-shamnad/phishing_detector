"""Trains the wording model, measures the whole checker and saves both results.

Run it from the main folder: python training/train.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from export import export

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    data = pd.read_csv(ROOT / 'training' / 'Phishing_Email.csv')
    data.columns = ['index', 'text', 'label']
    data = data.dropna(subset=['text'])
    phishing = data['label'] == 'Phishing Email'
    train, test, train_labels, test_labels = train_test_split(data['text'], phishing.astype(int), test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer()
    model = LogisticRegression().fit(vectorizer.fit_transform(train), train_labels)
    export(vectorizer, model, ROOT / 'checker' / 'model.json.gz')

    from checker.analyze import analyze  # after the new model is in place
    flagged = [analyze(text)['verdict'] == 'phishing' for text in test]
    pairs = list(zip(flagged, test_labels))
    results = {'total': len(pairs), 'phishing': sum(y for _, y in pairs), 'safe': sum(not y for _, y in pairs),
               'caught': sum(f and y for f, y in pairs), 'missed': sum(not f and y for f, y in pairs),
               'false_alarms': sum(f and not y for f, y in pairs), 'cleared': sum(not f and not y for f, y in pairs)}
    (ROOT / 'checker' / 'results.json').write_text(json.dumps({k: int(v) for k, v in results.items()}) + '\n')
    print(results)


if __name__ == '__main__':
    main()

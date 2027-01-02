"""Writes a trained scikit-learn model as plain numbers, so the app never has to load a pickle."""
import gzip
import json


def export(vectorizer, model, path):
    words = vectorizer.get_feature_names_out()
    data = {'start': float(model.intercept_[0]), 'words': list(words), 'idf': [round(float(x), 5) for x in vectorizer.idf_], 'weights': [round(float(x), 5) for x in model.coef_[0]]}
    with gzip.GzipFile(path, 'wb', mtime=0) as file:
        file.write(json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode())

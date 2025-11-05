"""
classifier_json_output.py
-------------------------------------
Batch inference for semantic classifier.
Supports all JSON input formats and outputs predictions with confidence.
"""

import os
import json
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_PATH = "semantic_classifier.joblib"
INPUT_FILE = "classifier_test_data.json"
OUTPUT_FILE = "classifier_output.json"


def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trained model not found: {path}")
    encoder, clf = joblib.load(path)
    print(f"✅ Loaded model from {path}")
    return encoder, clf


def load_queries(path=INPUT_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

    queries = []

    # --- Flexible handling ---
    if isinstance(data, list):
        if all(isinstance(i, str) for i in data):
            queries = data
        elif all(isinstance(i, dict) and "text" in i for i in data):
            queries = [i["text"] for i in data]
    elif isinstance(data, dict):
        # If dict has category lists (like your uploaded file)
        all_values = [v for v in data.values() if isinstance(v, list)]
        if all_values and all(isinstance(x, str) for v in all_values for x in v):
            for arr in all_values:
                queries.extend(arr)
        # Dict with a "queries" key
        elif "queries" in data and isinstance(data["queries"], list):
            queries = data["queries"]
        elif "texts" in data and isinstance(data["texts"], list):
            queries = data["texts"]
    else:
        raise ValueError("Unsupported JSON structure.")

    if not queries:
        raise ValueError("No queries found in the input JSON.")

    print(f"✅ Loaded {len(queries)} queries from {path}")
    return queries


def predict_batch(queries, encoder, clf):
    embeddings = encoder.encode(queries, show_progress_bar=False)
    preds = clf.predict(embeddings)
    probs = clf.predict_proba(embeddings)

    results = []
    for text, label, prob_row in zip(queries, preds, probs):
        conf = float(np.max(prob_row))
        label_probs = {cls: float(p) for cls, p in zip(clf.classes_, prob_row)}
        results.append({
            "text": text,
            "predicted_label": label,
            "confidence": round(conf, 4),
            "class_probabilities": label_probs
        })
    return results


def main():
    encoder, clf = load_model()
    queries = load_queries()
    results = predict_batch(queries, encoder, clf)

    with open(OUTPUT_FILE, "w", encoding="utf8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ Wrote {len(results)} results to {OUTPUT_FILE}")
    print(f"🔍 Sample output:\n{json.dumps(results[:3], indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

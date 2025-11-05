"""
train_classifier_semantic.py
---------------------------------------------------
Enhanced semantic intent classifier trainer (v2)

Supports 4 intent classes:
  1. SQL_ROUTE
  2. LLM_ANSWER_INTRO
  3. LLM_ANSWER_IRRELEVANT
  4. LLM_ANSWER_DATABASE

Features:
  - Loads all labeled and hard-negative datasets
  - Generates schema-based examples for SQL + DB intents
  - Runs 5-fold cross-validation with detailed metrics
  - Performs optional hyperparameter tuning
  - Saves both model and training summary (JSON + confusion matrix)
"""

import os
import json
import random
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
from collections import Counter
import seaborn as sns

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
BASE_FILE = "classifier_training_data.json"
NEG_FILE = "classifier_hard_negatives.json"
COGNITIVE_MAP_PATH = "adventureworks_cognitive_map.json"
MODEL_PATH = "semantic_classifier.joblib"
SUMMARY_PATH = "training_summary.json"

MAX_SYNTHETIC_SQL = 250
MAX_SYNTHETIC_DB = 100
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------
def load_json(path):
    if not os.path.exists(path):
        print(f"⚠️ Warning: {path} not found.")
        return {}
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)

def merge_dicts(*dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, []).extend(v)
    return out

# ---------------------------------------------------------------
# Schema-based Data Generation
# ---------------------------------------------------------------
def generate_sql_examples(map_path=COGNITIVE_MAP_PATH, max_examples=MAX_SYNTHETIC_SQL):
    if not os.path.exists(map_path):
        print("⚠️ No cognitive map found; skipping SQL example generation.")
        return {}
    with open(map_path, "r", encoding="utf8") as f:
        schema = json.load(f)

    templates = [
        "List all records from {table}",
        "Show me all {table} entries",
        "Find details of {table}",
        "Count rows in {table}",
        "Show {col} from {table}",
        "Find records where {col} is not null in {table}"
    ]

    examples = []
    all_tables = [(s, t, d) for s, tables in schema.items() for t, d in tables.items()]
    random.shuffle(all_tables)

    for schema_name, table_name, table_data in all_tables[:max_examples]:
        cols = [c["name"] for c in table_data.get("columns", []) if c.get("name")]
        template = random.choice(templates)
        if "{col}" in template and cols:
            col = random.choice(cols)
            query = template.format(table=f"{schema_name}.{table_name}", col=col)
        else:
            query = template.format(table=f"{schema_name}.{table_name}", col="")
        examples.append(query)

    print(f"✅ Generated {len(examples)} schema-based SQL_ROUTE examples.")
    return {"SQL_ROUTE": examples}

def generate_db_examples(map_path=COGNITIVE_MAP_PATH, max_examples=MAX_SYNTHETIC_DB):
    if not os.path.exists(map_path):
        print("⚠️ No cognitive map found; skipping DB-intent generation.")
        return {}
    with open(map_path, "r", encoding="utf8") as f:
        schema = json.load(f)

    templates = [
        "List all columns in {table}",
        "Describe table {table}",
        "What schema does {table} belong to?",
        "Explain relationship between {table1} and {table2}",
        "Which table stores information about {table}?",
        "Show structure of {table}",
        "Give column details of {table}",
        "What are the foreign keys in {table}?",
        "How is {table1} related to {table2}?",
        "Describe the schema {schema}"
    ]

    examples = []
    all_tables = [(s, t) for s, tables in schema.items() for t in tables.keys()]
    random.shuffle(all_tables)

    for i, (schema_name, table_name) in enumerate(all_tables[:max_examples]):
        t = random.choice(templates)
        schema2, table2 = random.choice(all_tables)
        text = t.format(
            table=f"{schema_name}.{table_name}",
            table1=f"{schema_name}.{table_name}",
            table2=f"{schema2}.{table2}",
            schema=schema_name
        )
        examples.append(text)

    print(f"✅ Generated {len(examples)} schema-based LLM_ANSWER_DATABASE examples.")
    return {"LLM_ANSWER_DATABASE": examples}

# ---------------------------------------------------------------
# Dataset Assembly
# ---------------------------------------------------------------
def build_dataset():
    base = load_json(BASE_FILE)
    neg = load_json(NEG_FILE)
    sql = generate_sql_examples()
    db = generate_db_examples()

    data = merge_dicts(base, neg, sql, db)
    X, y = [], []
    for label, texts in data.items():
        for text in texts:
            X.append(text.strip())
            y.append(label)

    counts = Counter(y)
    print("\n📊 Samples per class:")
    for label, count in counts.items():
        print(f"  {label}: {count}")
    print(f"\nTotal samples: {len(X)} across {len(set(y))} classes.\n")
    return X, y

# ---------------------------------------------------------------
# Train Model
# ---------------------------------------------------------------
def train():
    X, y = build_dataset()

    print("🔍 Encoding text using SentenceTransformer...")
    encoder = SentenceTransformer("all-mpnet-base-v2")  # higher-accuracy embeddings
    embeddings = encoder.encode(X, show_progress_bar=True)

    print("\n⚙️ Running Logistic Regression with hyperparameter search...")
    param_grid = {"C": [0.1, 1, 5, 10], "solver": ["liblinear", "lbfgs"]}
    base_clf = LogisticRegression(max_iter=1000)
    grid = GridSearchCV(base_clf, param_grid, cv=3, scoring="accuracy", verbose=1, n_jobs=-1)
    grid.fit(embeddings, y)

    clf = grid.best_estimator_
    print(f"✅ Best Params: {grid.best_params_}")

    # Cross-validation score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_val_score(clf, embeddings, y, cv=cv, scoring="accuracy")
    print(f"\n✅ Cross-validated Accuracy: {np.mean(scores):.4f}")

    # Final fit
    clf.fit(embeddings, y)
    preds = clf.predict(embeddings)
    print("\n📈 Training Set Report:")
    print(classification_report(y, preds, zero_division=0))

    # Confusion Matrix
    labels = sorted(list(set(y)))
    cm = confusion_matrix(y, preds, labels=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix (Training Set)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("📊 Confusion matrix saved as confusion_matrix.png")

    # Save model + encoder
    joblib.dump((encoder, clf), MODEL_PATH)
    print(f"\n💾 Saved trained model to {MODEL_PATH}")

    # Save summary JSON
    summary = {
        "best_params": grid.best_params_,
        "cross_val_accuracy": float(np.mean(scores)),
        "samples_per_class": dict(Counter(y)),
        "model_file": MODEL_PATH,
        "confusion_matrix_file": "confusion_matrix.png"
    }
    with open(SUMMARY_PATH, "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    print(f"📝 Training summary saved to {SUMMARY_PATH}")

# ---------------------------------------------------------------
if __name__ == "__main__":
    train()

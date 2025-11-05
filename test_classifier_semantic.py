import joblib
from sentence_transformers import SentenceTransformer

MODEL_PATH = "semantic_classifier.joblib"
encoder, clf = joblib.load(MODEL_PATH)

print("🧠 Interactive Classifier Test")
print("Type 'exit' to quit.\n")

while True:
    text = input("Query> ").strip()
    if text.lower() in ["exit", "quit"]:
        break
    vec = encoder.encode([text])
    probs = clf.predict_proba(vec)[0]
    label = clf.predict(vec)[0]
    print(f"Predicted: {label}")
    print("Probabilities:")
    for lbl, p in zip(clf.classes_, probs):
        print(f"  {lbl}: {p:.3f}")
    print()

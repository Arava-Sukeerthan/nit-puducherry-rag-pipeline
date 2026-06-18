
import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# CONFIGURATION
# =========================
RESULT_FILE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "evaluation_results_exp1.json"
)

# =========================
# LOAD MODEL
# =========================
print("\nLoading Sentence Transformer...\n")
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)
print("Model Loaded Successfully\n")

# =========================
# LOAD RESULTS
# =========================
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)
print(f"Loaded {len(results)} evaluation samples\n")

# =========================
# COMPUTE CONTEXT RELEVANCE (TOP-3 PER QUESTION)
# =========================
scores = []

for item in results:
    question = str(item["question"])
    q_emb = model.encode([question], convert_to_numpy=True)

    chunk_texts = []
    for chunk in item.get("retrieved_chunks", []):
        if isinstance(chunk, dict):
            chunk_texts.append(chunk.get("content", ""))
        else:
            chunk_texts.append(str(chunk))

    if not chunk_texts:
        scores.append(0.0)
        continue

    chunk_embs = model.encode(chunk_texts, convert_to_numpy=True)
    chunk_scores = cosine_similarity(q_emb, chunk_embs)[0]

    top3 = sorted(chunk_scores, reverse=True)[:3]
    scores.append(float(np.mean(top3)))

context_relevance = np.mean(scores)

# =========================
# REPORT
# =========================
print("\n" + "=" * 50)
print("CONTEXT RELEVANCE REPORT")
print("=" * 50)
print(f"Context Relevance : {context_relevance:.4f}")
print(f"Median            : {np.median(scores):.4f}")
print(f"75th Percentile   : {np.percentile(scores, 75):.4f}")
print(f"90th Percentile   : {np.percentile(scores, 90):.4f}")
print("=" * 50)

# =========================
# SAVE
# =========================
report = {
    "context_relevance": float(context_relevance),
    "scores": scores
}

OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "context_relevance"
)
with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")

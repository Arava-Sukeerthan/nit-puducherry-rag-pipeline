import sys
import os
import json
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# CONFIGURATION
# =========================
RESULT_FILE = sys.argv[1] if len(sys.argv) > 1 else "evaluation_results_exp1.json"

print(f"\nLoading results from: {RESULT_FILE}...\n")

file_path = os.path.join("src/outputs", RESULT_FILE)

with open(file_path, "r") as f:
    results = json.load(f)

print(f"Loaded {len(results)} evaluation samples\n")

# =========================
# LOAD MODEL
# =========================
print("\nLoading Sentence Transformer...\n")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
print("Model Loaded Successfully\n")

# =========================
# PREPARE CONTEXTS & ANSWERS
# =========================
contexts = []
answers = []

for item in results:
    context_parts = []
    # Handle different chunk formats
    chunks = item.get("retrieved_chunks", [])
    for chunk in chunks:
        if isinstance(chunk, dict):
            context_parts.append(chunk.get("content", ""))
        else:
            context_parts.append(str(chunk))
    
    context = " ".join(context_parts)
    

    answer = str(item.get("generated_answer", ""))

    contexts.append(context)
    answers.append(answer)

# =========================
# BATCH ENCODING
# =========================
print("Encoding Contexts...\n")
context_embeddings = model.encode(contexts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)

print("\nEncoding Answers...\n")
answer_embeddings = model.encode(answers, batch_size=32, show_progress_bar=True, convert_to_numpy=True)

# =========================
# COMPUTE FAITHFULNESS
# =========================
scores = []

for c_emb, a_emb in zip(context_embeddings, answer_embeddings):

    similarity = cosine_similarity([c_emb], [a_emb])[0][0]

    similarity = max(similarity, 0)

    scores.append(float(similarity))
    
    if similarity < 0:
        print("\nNEGATIVE FOUND:")
        print(similarity)
print(
    "\nMedian:",
    np.median(scores)
)

print(
    "75th Percentile:",
    np.percentile(scores,75)
)

print(
    "90th Percentile:",
    np.percentile(scores,90)
)

faithfulness_score = np.mean(scores)


# =========================
# REPORT & SAVE
# =========================
print("\n" + "=" * 50)
print("FAITHFULNESS REPORT")
print("=" * 50)
print(f"Faithfulness Score : {faithfulness_score:.4f}")
print("=" * 50)

report = {"faithfulness": float(faithfulness_score)}

OUTPUT_FILE = RESULT_FILE.replace("evaluation_results", "faithfulness")
output_path = os.path.join("src/outputs", OUTPUT_FILE)

with open(output_path, "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: {output_path}")
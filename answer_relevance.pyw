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
# FIXED: Corrected path with f-string
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)

print(f"Loaded {len(results)} evaluation samples\n")

# =========================
# PREPARE DATA
# =========================
questions = []
answers = []

for item in results:
    questions.append(str(item["question"]))
    answers.append(str(item["generated_answer"]))

# =========================
# BATCH ENCODING
# =========================
print("Encoding Questions...\n")

question_embeddings = model.encode(
    questions,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("\nEncoding Answers...\n")

answer_embeddings = model.encode(
    answers,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

# =========================
# COMPUTE ANSWER RELEVANCE
# =========================
scores = []

for q_emb, a_emb in zip(question_embeddings, answer_embeddings):
    similarity = cosine_similarity([q_emb], [a_emb])[0][0]
    scores.append(float(similarity))

answer_relevance = np.mean(scores)

# =========================
# REPORT
# =========================
print("\n")
print("=" * 50)
print("ANSWER RELEVANCE REPORT")
print("=" * 50)

print(f"Answer Relevance : {answer_relevance:.4f}")
print("=" * 50)

# =========================
# SAVE
# =========================
# FIXED: Defined report dictionary and dynamic output filename
report = {
    "answer_relevance": float(answer_relevance)
}

OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "answer_relevance"
)

with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")
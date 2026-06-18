import sys
import json
import numpy as np
from rouge_score import rouge_scorer

# =========================
# CONFIGURATION
# =========================
RESULT_FILE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "evaluation_results_exp1.json"
)

# =========================
# LOAD RESULTS
# =========================
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)

scorer = rouge_scorer.RougeScorer(
    ['rougeL'],
    use_stemmer=True
)

precision_scores = []
recall_scores = []
mrr_scores = []
hit_scores = []
ndcg_scores = []

for item in results:
    gt = item["ground_truth"]
    retrieved = item["retrieved_chunks"][:5]
    relevance = []

    for chunk in retrieved:
        if isinstance(chunk, dict):
            chunk_text = chunk.get("content", "")
        else:
            chunk_text = str(chunk)

        score = scorer.score(
            gt,
            chunk_text
        )["rougeL"].fmeasure

        relevance.append(score)

    print("\nQUESTION:")
    print(item["question"])

    print("\nROUGE SCORES:")
    print(relevance)

    binary = [1 if x > 0.15 else 0 for x in relevance]  # more meaningful threshold

    precision = sum(binary) / 5
    hit = 1 if sum(binary) > 0 else 0

    rank = None
    for i, r in enumerate(binary):
        if r == 1:
            rank = i + 1
            break

    mrr = 0 if rank is None else 1 / rank

    dcg = 0
    for i, r in enumerate(relevance):
        dcg += r / np.log2(i + 2)

    ideal = sorted(relevance, reverse=True)
    idcg = 0
    for i, r in enumerate(ideal):
        idcg += r / np.log2(i + 2)

    ndcg = 0 if idcg == 0 else dcg / idcg

    precision_scores.append(precision)
    recall_scores.append(min(1, sum(binary)))
    mrr_scores.append(mrr)
    hit_scores.append(hit)
    ndcg_scores.append(ndcg)

# =========================
# REPORT
# =========================
print("\n" + "=" * 30)
print("RETRIEVAL METRICS REPORT")
print("=" * 30)
print(f"Precision@5 : {np.mean(precision_scores):.4f}")
print(f"Recall@5    : {np.mean(recall_scores):.4f}")
print(f"MRR         : {np.mean(mrr_scores):.4f}")
print(f"NDCG@5      : {np.mean(ndcg_scores):.4f}")
print(f"HitRate@5   : {np.mean(hit_scores):.4f}")

# =========================
# SAVE
# =========================
report = {
    "Precision@5": float(np.mean(precision_scores)),
    "Recall@5": float(np.mean(recall_scores)),
    "MRR": float(np.mean(mrr_scores)),
    "NDCG@5": float(np.mean(ndcg_scores)),
    "HitRate@5": float(np.mean(hit_scores))
}

OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "retrieval_metrics"
)

with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")
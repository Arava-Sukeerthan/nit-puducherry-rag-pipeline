import sys
import json
import numpy as np
import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from rouge_score import rouge_scorer
from bert_score import score
from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.meteor_score import meteor_score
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
# LOAD RESULTS
# =========================
# FIXED: Used f-string for correct path
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)

predictions = []
references = []

for item in results:
    predictions.append(item["generated_answer"])
    references.append(item["ground_truth"])

# =========================
# ROUGE
# =========================
rouge1_scores = []
rouge2_scores = []
rougel_scores = []

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

for pred, ref in zip(predictions, references):
    scores = scorer.score(ref, pred)
    rouge1_scores.append(scores["rouge1"].fmeasure)
    rouge2_scores.append(scores["rouge2"].fmeasure)
    rougel_scores.append(scores["rougeL"].fmeasure)

# =========================
# BLEU
# =========================
bleu_scores = []

for pred, ref in zip(predictions, references):
    bleu = sentence_bleu([ref.split()], pred.split())
    bleu_scores.append(bleu)

# =========================
# METEOR
# =========================
meteor_scores = []

for pred, ref in zip(predictions, references):
    meteor = meteor_score([ref.split()], pred.split())
    meteor_scores.append(meteor)

# =========================
# BERTScore
# =========================
print("\nComputing BERTScore...")
P, R, F1 = score(
    predictions, 
    references, 
    lang="en", 
    verbose=True
)

# =========================
# SEMANTIC SIMILARITY
# =========================
print("\nComputing Semantic Similarity...")
semantic_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

pred_embeddings = semantic_model.encode(predictions, batch_size=32, show_progress_bar=True)
ref_embeddings = semantic_model.encode(references, batch_size=32, show_progress_bar=True)

semantic_scores = []
for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
    similarity = cosine_similarity([pred_emb], [ref_emb])[0][0]
    semantic_scores.append(similarity)

# =========================
# FINAL REPORT
# =========================
print("\n" + "=" * 60)
print("GENERATION METRICS REPORT")
print("=" * 60)

print(f"ROUGE-1             : {np.mean(rouge1_scores):.4f}")
print(f"ROUGE-2             : {np.mean(rouge2_scores):.4f}")
print(f"ROUGE-L             : {np.mean(rougel_scores):.4f}")
print(f"BLEU                : {np.mean(bleu_scores):.4f}")
print(f"METEOR              : {np.mean(meteor_scores):.4f}")
print(f"BERTScore-F1        : {F1.mean().item():.4f}")
print(f"Semantic Similarity : {np.mean(semantic_scores):.4f}")
print("=" * 60)

report = {
    "ROUGE-1": float(np.mean(rouge1_scores)),
    "ROUGE-2": float(np.mean(rouge2_scores)),
    "ROUGE-L": float(np.mean(rougel_scores)),
    "BLEU": float(np.mean(bleu_scores)),
    "METEOR": float(np.mean(meteor_scores)),
    "BERTScore-F1": float(F1.mean().item()),
    "Semantic Similarity": float(np.mean(semantic_scores))
}

# =========================
# SAVE
# =========================
OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "generation_metrics"
)

# FIXED: Used f-string for output path
with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")
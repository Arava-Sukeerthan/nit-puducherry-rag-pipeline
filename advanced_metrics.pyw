import sys
import json
import numpy as np
import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.meteor_score import meteor_score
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
# FIXED: Added f-string and 'as f'
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)

# =========================
# STORAGE
# =========================
bleu1_scores = []
bleu2_scores = []
bleu4_scores = []
meteor_scores = []
rouge1_scores = []
rouge2_scores = []
rougeL_scores = []
answer_f1_scores = []

scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL'],
    use_stemmer=True
)

# =========================
# TOKEN F1
# =========================
def compute_f1(pred, truth):
    pred_tokens = pred.lower().split()
    truth_tokens = truth.lower().split()
    common = set(pred_tokens) & set(truth_tokens)
    if len(common) == 0:
        return 0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)

# =========================
# LOOP
# =========================
for item in results:
    pred = item["generated_answer"]
    gt = item["ground_truth"]

    pred_tokens = pred.split()
    gt_tokens = gt.split()

    bleu1_scores.append(sentence_bleu([gt_tokens], pred_tokens, weights=(1, 0, 0, 0)))
    bleu2_scores.append(sentence_bleu([gt_tokens], pred_tokens, weights=(0.5, 0.5, 0, 0)))
    bleu4_scores.append(sentence_bleu([gt_tokens], pred_tokens))
    meteor_scores.append(meteor_score([gt_tokens], pred_tokens))

    rouge = scorer.score(gt, pred)
    rouge1_scores.append(rouge["rouge1"].fmeasure)
    rouge2_scores.append(rouge["rouge2"].fmeasure)
    rougeL_scores.append(rouge["rougeL"].fmeasure)

    answer_f1_scores.append(compute_f1(pred, gt))

# =========================
# REPORT
# =========================
print("\n" + "=" * 30)
print("GENERATION METRICS")
print("=" * 30)
print(f"BLEU-1    : {np.mean(bleu1_scores):.4f}")
print(f"BLEU-2    : {np.mean(bleu2_scores):.4f}")
print(f"BLEU-4    : {np.mean(bleu4_scores):.4f}")
print(f"ROUGE-1   : {np.mean(rouge1_scores):.4f}")
print(f"ROUGE-2   : {np.mean(rouge2_scores):.4f}")
print(f"ROUGE-L   : {np.mean(rougeL_scores):.4f}")
print(f"METEOR    : {np.mean(meteor_scores):.4f}")
print(f"Answer F1 : {np.mean(answer_f1_scores):.4f}")

# =========================
# SAVE REPORT
# =========================
report = {
    "BLEU-1": float(np.mean(bleu1_scores)),
    "BLEU-2": float(np.mean(bleu2_scores)),
    "BLEU-4": float(np.mean(bleu4_scores)),
    "ROUGE-1": float(np.mean(rouge1_scores)),
    "ROUGE-2": float(np.mean(rouge2_scores)),
    "ROUGE-L": float(np.mean(rougeL_scores)),
    "METEOR": float(np.mean(meteor_scores)),
    "Answer F1": float(np.mean(answer_f1_scores))
}

OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "generation_metrics"
)

with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")
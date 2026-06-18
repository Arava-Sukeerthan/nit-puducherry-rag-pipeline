import json
import numpy as np

from rouge_score import rouge_scorer

with open(
    "src/outputs/evaluation_results.json",
    "r"
) as f:

    results = json.load(f)

scorer = rouge_scorer.RougeScorer(
    ['rougeL'],
    use_stemmer=True
)

category_scores = {}

for item in results:

    category = item["category"]

    gt = item["ground_truth"]

    pred = item["generated_answer"]

    rouge = scorer.score(
        gt,
        pred
    )["rougeL"].fmeasure

    if category not in category_scores:

        category_scores[category] = []

    category_scores[category].append(
        rouge
    )

print("\n==============================")
print("CATEGORY-WISE PERFORMANCE")
print("==============================\n")

for category, scores in category_scores.items():

    print(
        f"{category:<20}: {np.mean(scores):.4f}"
    )
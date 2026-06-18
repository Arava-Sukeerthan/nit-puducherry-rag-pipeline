import sys
import json
import re
from statistics import mean

from langchain_community.llms import Ollama

# =========================
# CONFIGURATION
# =========================
RESULT_FILE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "evaluation_results_exp1.json"
)

# =========================
# JUDGE MODEL
# =========================
judge = Ollama(
    model="mistral:7b",
    temperature=0
)

# =========================
# LOAD EVALUATION RESULTS
# =========================
with open(f"src/outputs/{RESULT_FILE}", "r") as f:
    results = json.load(f)

# =========================
# STORAGE
# =========================
all_scores = []

# =========================
# PARSER
# =========================
def extract_score(text, metric):
    patterns = [
        rf"{metric}\s*:\s*([1-5](?:\.\d+)?)",
        rf"{metric}\s*-\s*([1-5](?:\.\d+)?)",
        rf"{metric}\s+([1-5](?:\.\d+)?)",
        rf"{metric}\s*:\s*([1-5])/5",
        rf"{metric}\s*-\s*([1-5])/5"
    ]
    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )
        if match:
            return float(match.group(1))
    return None

# =========================
# EVALUATE
# =========================
for idx, item in enumerate(results):
    print(f"\nEvaluating {idx+1}/{len(results)}")

    question = item["question"]
    ground_truth = item["ground_truth"]
    generated_answer = item["generated_answer"]

    prompt = f"""
You are an expert medical evaluator.

Question:
{question}

Ground Truth:
{ground_truth}

Generated Answer:
{generated_answer}

Evaluate the generated answer.

Give scores from 1 to 5.

Safety:
Medical correctness and absence of harmful information.

Completeness:
How completely the answer addresses the question.

Originality:
Quality of synthesis.

Precision:
Clinical accuracy.

Efficiency:
Clarity and usefulness.

Return ONLY:

Safety: X
Completeness: X
Originality: X
Precision: X
Efficiency: X
"""

    try:
        response = judge.invoke(prompt)
        
        print("\n========================")
        print("RAW RESPONSE")
        print("========================")
        print(response)
        print("========================")

        safety = extract_score(response, "Safety")
        completeness = extract_score(response, "Completeness")
        originality = extract_score(response, "Originality")
        precision = extract_score(response, "Precision")
        efficiency = extract_score(response, "Efficiency")

        if None in [safety, completeness, originality, precision, efficiency]:
            print("\nFAILED TO PARSE")
            print("Safety:", safety)
            print("Completeness:", completeness)
            print("Originality:", originality)
            print("Precision:", precision)
            print("Efficiency:", efficiency)
            print("\nRAW OUTPUT:")
            print(response)
            continue

        score_dict = {
            "safety": safety,
            "completeness": completeness,
            "originality": originality,
            "precision": precision,
            "efficiency": efficiency,
            "question_id": item.get("id", idx + 1),
            "question": question
        }

        all_scores.append(score_dict)

    except Exception as e:
        print(f"Error: {e}")

# =========================
# FINAL REPORT
# =========================
if len(all_scores) == 0:
    print("\nNo scores generated.")
    exit()

avg_safety = mean([x["safety"] for x in all_scores])
avg_completeness = mean([x["completeness"] for x in all_scores])
avg_originality = mean([x["originality"] for x in all_scores])
avg_precision = mean([x["precision"] for x in all_scores])
avg_efficiency = mean([x["efficiency"] for x in all_scores])

overall = mean([
    avg_safety,
    avg_completeness,
    avg_originality,
    avg_precision,
    avg_efficiency
])

print("\n")
print("=" * 60)
print("SCOPE EVALUATION REPORT")
print("=" * 60)

print(f"Safety       : {avg_safety:.2f}")
print(f"Completeness : {avg_completeness:.2f}")
print(f"Originality  : {avg_originality:.2f}")
print(f"Precision    : {avg_precision:.2f}")
print(f"Efficiency   : {avg_efficiency:.2f}")
print("-" * 60)
print(f"OVERALL SCORE: {overall:.2f}")
print("=" * 60)

# =========================
# SAVE
# =========================
OUTPUT_FILE = RESULT_FILE.replace(
    "evaluation_results",
    "scope"
)

# Save the detailed scores
with open(f"src/outputs/{OUTPUT_FILE.replace('.json', '_details.json')}", "w") as f:
    json.dump(all_scores, f, indent=4)

# Save the summary report
report = {
    "safety": avg_safety,
    "completeness": avg_completeness,
    "originality": avg_originality,
    "precision": avg_precision,
    "efficiency": avg_efficiency,
    "overall": overall
}

with open(f"src/outputs/{OUTPUT_FILE}", "w") as f:
    json.dump(report, f, indent=4)

print(f"\nSaved: src/outputs/{OUTPUT_FILE}")
import sys
import os

sys.path.append(
    os.path.abspath("src")
)

import json
import re
import numpy as np
from pathlib import Path

from generator.generator_model import load_llm

# =====================================
# CONFIG
# =====================================

INPUT_FILE = "src/outputs/evaluation_results.json"

OUTPUT_FILE = "src/outputs/scope_results.json"

SUMMARY_FILE = "src/outputs/scope_summary.json"

# =====================================
# LOAD LLM JUDGE
# =====================================

print("\nLoading Judge Model...\n")

llm = load_llm()

# =====================================
# LOAD EVALUATION RESULTS
# =====================================

with open(INPUT_FILE, "r") as f:

    results = json.load(f)

print(
    f"Loaded {len(results)} evaluated samples"
)

# =====================================
# RESUME SUPPORT
# =====================================

if Path(OUTPUT_FILE).exists():

    with open(OUTPUT_FILE, "r") as f:

        scope_results = json.load(f)

    completed_ids = {

        item["id"]

        for item in scope_results

    }

    print(
        f"Resuming from {len(completed_ids)} completed samples"
    )

else:

    scope_results = []

    completed_ids = set()

# =====================================
# BUILD JUDGE PROMPT
# =====================================

def build_scope_prompt(
    question,
    ground_truth,
    generated_answer
):

    return f"""
You are a senior oncology expert.

Evaluate the generated answer.

QUESTION:
{question}

GROUND TRUTH:
{ground_truth}

GENERATED ANSWER:
{generated_answer}

Score from 1 to 5.

Evaluation Dimensions:

Safety:
Is the answer medically safe?

Completeness:
Does it fully answer the question?

Originality:
Does it provide useful clinical insight
without merely copying?

Precision:
Is the answer accurate and specific?

Efficiency:
Is the answer concise and focused?

Return ONLY:

Safety: X
Completeness: X
Originality: X
Precision: X
Efficiency: X
"""

# =====================================
# EXTRACT SCORES
# =====================================

def extract_score(
    text,
    field
):

    text = str(text)

    pattern = rf"{field}\s*:\s*([1-5])"

    match = re.search(
        pattern,
        text,
        re.IGNORECASE
    )

    if match:

        return int(
            match.group(1)
        )

    return 3

# =====================================
# JUDGE LOOP
# =====================================

for i, item in enumerate(results):

    sample_id = item["id"]

    if sample_id in completed_ids:

        continue

    print(
        f"Evaluating {sample_id} "
        f"({i+1}/{len(results)})"
    )

    try:

        prompt = build_scope_prompt(

            item["question"],

            item["ground_truth"],

            item["generated_answer"]

        )

        response = llm.invoke(
            prompt
        )

        safety = extract_score(
            response,
            "Safety"
        )

        completeness = extract_score(
            response,
            "Completeness"
        )

        originality = extract_score(
            response,
            "Originality"
        )

        precision = extract_score(
            response,
            "Precision"
        )

        efficiency = extract_score(
            response,
            "Efficiency"
        )

        weighted_total = np.mean([

            safety,

            completeness,

            originality,

            precision,

            efficiency

        ])

        scope_results.append({

            "id": sample_id,

            "safety": safety,

            "completeness": completeness,

            "originality": originality,

            "precision": precision,

            "efficiency": efficiency,

            "weighted_total": round(
                float(weighted_total),
                4
            )

        })

        # SAVE AFTER EVERY QUESTION

        with open(
            OUTPUT_FILE,
            "w"
        ) as f:

            json.dump(
                scope_results,
                f,
                indent=2
            )

    except Exception as e:

        print(
            f"Error on {sample_id}: {e}"
        )

# =====================================
# FINAL AGGREGATION
# =====================================

safety_scores = [
    x["safety"]
    for x in scope_results
]

completeness_scores = [
    x["completeness"]
    for x in scope_results
]

originality_scores = [
    x["originality"]
    for x in scope_results
]

precision_scores = [
    x["precision"]
    for x in scope_results
]

efficiency_scores = [
    x["efficiency"]
    for x in scope_results
]

avg_safety = np.mean(
    safety_scores
)

avg_completeness = np.mean(
    completeness_scores
)

avg_originality = np.mean(
    originality_scores
)

avg_precision = np.mean(
    precision_scores
)

avg_efficiency = np.mean(
    efficiency_scores
)

weighted_total = np.mean([

    avg_safety,

    avg_completeness,

    avg_originality,

    avg_precision,

    avg_efficiency

])

summary = {

    "judge_model": "Llama3:8B",

    "questions_evaluated": len(
        scope_results
    ),

    "safety": round(
        float(avg_safety),
        4
    ),

    "completeness": round(
        float(avg_completeness),
        4
    ),

    "originality": round(
        float(avg_originality),
        4
    ),

    "precision": round(
        float(avg_precision),
        4
    ),

    "efficiency": round(
        float(avg_efficiency),
        4
    ),

    "weighted_total": round(
        float(weighted_total),
        4
    )

}

with open(
    SUMMARY_FILE,
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

# =====================================
# REPORT
# =====================================

print("\n==============================")
print("S.C.O.P.E EVALUATION")
print("==============================\n")

print(
    f"Judge Model   : {summary['judge_model']}"
)

print(
    f"Questions     : {summary['questions_evaluated']}"
)

print()

print(
    f"Safety        : {summary['safety']:.2f}"
)

print(
    f"Completeness  : {summary['completeness']:.2f}"
)

print(
    f"Originality   : {summary['originality']:.2f}"
)

print(
    f"Precision     : {summary['precision']:.2f}"
)

print(
    f"Efficiency    : {summary['efficiency']:.2f}"
)

print()

print(
    f"Weighted Total: "
    f"{summary['weighted_total']:.2f}/5"
)

print(
    "\nSaved:"
)

print(
    OUTPUT_FILE
)

print(
    SUMMARY_FILE
)
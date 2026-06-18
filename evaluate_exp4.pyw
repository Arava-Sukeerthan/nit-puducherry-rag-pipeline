import sys
import os
import json

sys.path.append(os.path.abspath("src"))

from generator.generator_model import (
    load_llm
)

# =========================
# LOAD SYSTEM
# =========================

print("\nLoading System...\n")

llm = load_llm()

print("\nSystem Loaded Successfully\n")

# =========================
# LOAD DATASET
# =========================

with open("data/qa_dataset.json", "r") as f:
    dataset = json.load(f)

print(f"\nLoaded {len(dataset)} questions\n")

# =========================
# EVALUATION LOOP
# =========================

results = []

for sample in dataset:
    question = sample["q"]
    ground_truth = sample["a"]
    print(f"\nRunning {sample['id']}")

    try:
        # STEP 9: Invoke LLM directly
        response = llm.invoke(
            question
        )

        # STEP 10: Create result dictionary
        result = {
            "question": question,
            "ground_truth": ground_truth,
            "generated_answer": response
        }

        results.append(result)

        # SAVE AFTER EVERY QUESTION
        with open("src/outputs/evaluation_results_exp4.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"Saved {sample['id']}")

    except Exception as e:
        print(f"Error: {e}")

# =========================
# SAVE RESULTS (FINAL)
# =========================

with open("src/outputs/evaluation_results_exp4.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nEvaluation Results Saved")
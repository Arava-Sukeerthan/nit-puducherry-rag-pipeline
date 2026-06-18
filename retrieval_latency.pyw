import json
import sys
import numpy as np

RESULT_FILE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "evaluation_results_exp1.json"
)

with open(
    f"src/outputs/{RESULT_FILE}",
    "r"
) as f:

    results = json.load(f)

times = []

for item in results:

    if "retrieval_time" in item:

        times.append(
            item["retrieval_time"]
        )

print("\n======================")
print("RETRIEVAL LATENCY")
print("======================")

print(
    f"Average: {np.mean(times):.4f} sec"
)

print(
    f"Min: {np.min(times):.4f} sec"
)

print(
    f"Max: {np.max(times):.4f} sec"
)

print("======================")
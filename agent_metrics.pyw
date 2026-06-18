import json
import numpy as np

with open(
    "src/outputs/evaluation_results.json"
) as f:

    results=json.load(f)

avg_iters=np.mean([
    r["agent_iterations"]
    for r in results
])

print(
    f"Avg Agent Iters : {avg_iters:.4f}"
)
import json
import os

EXPERIMENTS = [

    "evaluation_results_exp1.json",

    "evaluation_results_exp2.json",

    "evaluation_results_exp3.json",

    "evaluation_results_exp4.json"

]

for exp in EXPERIMENTS:

    print("\n======================")
    print(exp)
    print("======================")

    os.system(

        f"python src/evaluation/faithfulness_metrics.py {exp}"

    )

    os.system(

        f"python src/evaluation/context_relevance.py {exp}"

    )

    os.system(

        f"python src/evaluation/answer_relevance.py {exp}"

    )

    os.system(

        f"python src/evaluation/generation_metrics.py {exp}"

    )

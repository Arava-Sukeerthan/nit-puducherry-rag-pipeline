import re

from langchain_community.llms import Ollama

judge = Ollama(
    model="llama3:8b",
    temperature=0
)

def evaluate_response(
    query,
    answer
):

    print("\nREWARD MODEL CALLED")

    prompt = f"""
Question:
{query}

Answer:
{answer}

Give a score from 1 to 10.

Return ONLY:

SCORE: X
"""

    try:

        print("BEFORE JUDGE INVOKE")

        result = judge.invoke(prompt)

        print("AFTER JUDGE INVOKE")

        print("RAW RESULT:")
        print(result)

        match = re.search(
            r"(\d+)",
            str(result)
        )

        if match:

            score = int(
                match.group(1)
            )

            print(
                f"EXTRACTED SCORE: {score}"
            )

            return score

        print("NO SCORE FOUND")

        return 5

    except Exception as e:

        print(
            f"REWARD MODEL ERROR: {e}"
        )

        return 5
from langchain_community.llms import Ollama

refiner = Ollama(
    model="llama3:8b",
    temperature=0
)

def refine_response(
    query,
    answer
):

    prompt = f"""
You are a senior oncology consultant.

Question:
{query}

Draft Answer:
{answer}

Improve:

- Medical accuracy
- Completeness
- Clinical usefulness
- Evidence based reasoning

Return only the improved answer.
"""

    return refiner.invoke(
        prompt
    )
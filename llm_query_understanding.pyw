import json
import re

from langchain_community.llms import Ollama

# =========================
# LOAD QUERY AGENT
# =========================

query_agent = Ollama(
    model="llama3:8b",
    temperature=0
)

# =========================
# QUERY UNDERSTANDING AGENT
# =========================

def analyze_query(query):

    prompt = f"""
You are an expert oncology query understanding agent.

Analyze the medical question.

Return ONLY valid JSON.

Question:
{query}

TASKS:

1. Classify question type(s)

Allowed values:

- DIAGNOSIS
- TREATMENT
- SCREENING
- PROGNOSIS
- RADIOLOGY
- PREVENTION
- GENERAL

Multiple labels are allowed.

--------------------------------------------------

2. Extract Clinical Intents

Examples:

- diagnosis
- treatment
- screening
- prognosis
- prevention
- staging
- followup
- radiology

--------------------------------------------------

3. Extract Medical Entities

Examples:

- melanoma
- breast cancer
- oral cancer
- ABCD criteria
- immunotherapy

--------------------------------------------------

4. Generate Retrieval Intents

Choose from:

- clinical
- guideline
- diagnostic
- therapeutic
- outcome
- research

--------------------------------------------------

5.Generate EXACTLY 3 highly focused retrieval subqueries.

Rules:

- Preserve medical entities.
- Preserve treatment names.
- Preserve diagnosis terms.
- Do not broaden the topic.
- Do not generate literature review queries.
- Do not generate outcome-analysis queries.
- Do not generate research-oriented queries.

Return only retrieval-focused reformulations.

--------------------------------------------------

6. Provide confidence score.

Range:
0.0 to 1.0

--------------------------------------------------

Return ONLY JSON.

Example:

{{
  "question_types": ["SCREENING","DIAGNOSIS"],

  "clinical_intents": [
      "screening",
      "diagnosis"
  ],

  "medical_entities": [
      "melanoma",
      "ABCD criteria"
  ],

  "retrieval_intents": [
      "clinical",
      "guideline",
      "diagnostic",
      "outcome",
      "research"
  ],

  "confidence": 0.95,

  "generated_subqueries": [
      "Clinical significance of ABCD criteria in melanoma screening",

      "NCCN guideline recommendations for melanoma screening using ABCD criteria",

      "Diagnostic role of ABCD criteria in melanoma detection",

      "Clinical outcomes associated with early melanoma detection using ABCD criteria",

      "Recent research advances in melanoma screening and ABCD assessment"
  ]
}}
"""

    try:

        response = query_agent.invoke(prompt)

        match = re.search(
            r"\{.*\}",
            response,
            re.DOTALL
        )

        if match:

            parsed = json.loads(
                match.group()
            )

            return parsed

    except Exception as e:

        print(
            f"Query Agent Error: {e}"
        )

    return {

        "question_types": [
            "GENERAL"
        ],

        "clinical_intents": [
            "general"
        ],

        "medical_entities": [],

        "retrieval_intents": [
            "clinical"
        ],

        "confidence": 0.50,

        "generated_subqueries": [
            query
        ]
    }


# =========================
# TEST
# =========================

if __name__ == "__main__":

    query = input("Query: ")

    result = analyze_query(query)

    print(
        json.dumps(
            result,
            indent=4
        )
    )
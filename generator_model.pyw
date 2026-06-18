from langchain_community.llms import Ollama
from memory.memory_store import retrieve_memory
from memory.session_memory import get_recent_history
from memory.memory_summarizer import summarize_conversation
from optimization.reinforcement_optimizer import (
    optimize_response
)

# =========================
# LOAD MODEL
# =========================

def load_llm(model_name="llama3:8b"):
    llm = Ollama(
        model="llama3:8b",
        temperature=0.0,
        num_predict=768,
        num_ctx=8192
    )
    print(f"\nLLM Loaded Successfully: {model_name}")
    return llm

# =========================
# BUILD PROMPT
# =========================

def build_prompt(query, context):
    # Grab the recent history and generate the summary HERE so it updates every turn
    history = get_recent_history()
    conversation_summary = summarize_conversation(history)

    # Added your print statements exactly where they belong!
    print("\n========== SUMMARY ==========")
    print(conversation_summary)
    print("=============================")

    try:
        memories = []
        print("\n========== MEMORY ==========")
        for mem in memories:
            print(mem.get("query", ""))
        print("============================")
    except Exception as e:
        print(f"Memory Retrieval Error: {e}")
        memories = []

    memory_context = ""

    for mem in memories:
        memory_context += f"""

Relevant Previous Conversation

Question:
{mem.get('query','')}

Answer:
{mem.get('answer','')}

Question Type:
{mem.get('question_type','GENERAL')}

Medical Entities:
{mem.get('entities',[])}

"""

    prompt = f"""

You are an expert oncology clinical assistant.

Answer ONLY using:

1. Retrieved medical evidence
2. Relevant previous conversation memory

Requirements:

- Be medically accurate.
- Do not hallucinate.
- Use evidence-based reasoning.
- Prioritize guideline-based information.
- Be concise and professional.
- Ignore irrelevant memory.
=================================================
RETRIEVED MEDICAL EVIDENCE
=================================================

{context}
=================================================
CONVERSATION SUMMARY
=================================================

{conversation_summary}



=================================================
MEMORY CONTEXT
=================================================

{memory_context}



=================================================
CURRENT QUESTION
=================================================

{query}

=================================================
RESPONSE FORMAT
=================================================
Answer the CURRENT QUESTION directly first.

Requirements:
- Answer the exact question asked.
- Do not repeat the question.
- Do not repeat context.
- Do not summarize unrelated information.
- Focus only on information needed to answer the question.

Response Format:

Direct Answer:

Clinical Explanation:

Key Clinical Points:

"""

    return prompt

# =========================
# STREAM RESPONSE
# =========================

def stream_response(llm, query, context):
    prompt = build_prompt(query, context)
    return llm.stream(prompt)

# =========================
# NORMALIZE OUTPUT
# =========================

def normalize_output(response):
    response = str(response)
    response = response.replace("#### Direct Answer", "Direct Answer:")
    response = response.replace("### Direct Answer", "Direct Answer:")
    response = response.replace("#### Clinical Explanation", "Clinical Explanation:")
    response = response.replace("### Clinical Explanation", "Clinical Explanation:")
    response = response.replace("#### Key Clinical Points", "Key Clinical Points:")
    response = response.replace("### Key Clinical Points", "Key Clinical Points:")
    return response

# =========================
# GENERATE RESPONSE
# =========================

def generate_response(llm, query, context):
    try:
        prompt = build_prompt(query, context)
        response = llm.invoke(prompt)

        # FIXED: Indented these statements inside the try/except block
        print("\nBEFORE OPTIMIZER")

        #response = optimize_response(
         #   query,
          #  response
        #)

        print("\nAFTER OPTIMIZER")

        if response is None:
            return "EMPTY_RESPONSE"

        response = str(response).strip()
        if len(response) == 0:
            return "EMPTY_RESPONSE"

        response = normalize_output(response)
        return response

    except Exception as e:
        print(f"Generation Error: {e}")
        return f"Generation Error: {str(e)}"

# =========================
# CONFIDENCE CHECK
# =========================

def response_quality_check(response):
    low_confidence_phrases = [
        "i don't know",
        "unclear",
        "insufficient",
        "not enough context",
        "cannot determine",
        "not available",
        "no information"
    ]
    response_lower = response.lower()
    for phrase in low_confidence_phrases:
        if phrase in response_lower:
            return "LOW"
    return "HIGH"

# =========================
# FORMAT RESPONSE
# =========================

def format_response(response, confidence):
    final_output = f"""

========================================
LAQA-MEDICAL RESPONSE
========================================

Confidence Level: {confidence}

----------------------------------------
GENERATED ANSWER
----------------------------------------

{response}

========================================

"""
    return final_output
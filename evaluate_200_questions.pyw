import json
import pandas as pd

from retrieval.hybrid_retriever import (
    load_chunks,
    load_faiss,
    load_models,
    initialize_bm25
)
from retrieval.agentic_retriever import (
    run_agentic_retrieval
)

from generator.generator_model import (
    load_llm,
    stream_response
)

from evaluation.hallucination_detector import (
    detect_hallucination
)

# =========================
# LOAD SYSTEM
# =========================

print("Loading System...")

chunks = load_chunks()

index = load_faiss()

embedding_model, reranker = load_models()

bm25 = initialize_bm25(chunks)

llm = load_llm()

print("System Loaded")

# =========================
# LOAD QUESTIONS
# =========================

with open(
    "evaluation_questions.json",
    "r"
) as f:

    questions = json.load(f)

print(
    f"Loaded {len(questions)} Questions"
)

results = []

# =========================
# EVALUATION LOOP
# =========================

for item in questions:

    qid = item["id"]

    query = item["q"]

    ground_truth = item["a"]

    category = item["category"]

    difficulty = item["difficulty"]

    print(f"Running {qid}")

    # ---------------------
    # RETRIEVAL
    # ---------------------

    agentic_output = run_agentic_retrieval(

        query,

        embedding_model,

        reranker,

        index,

        bm25,

        chunks

    )

    retrieved_chunks = (

        agentic_output["retrieved_chunks"]

    )

    context = (

        agentic_output["context"]

    )

    # ---------------------
    # GENERATION
    # ---------------------

    generated_answer = ""

    for token in stream_response(

        llm,

        query,

        context

    ):

        generated_answer += token

    # ---------------------
    # HALLUCINATION CHECK
    # ---------------------

    validation = detect_hallucination(

        generated_answer,

        context

    )

    # ---------------------
    # SAVE RESULT
    # ---------------------

    results.append({

        "id": qid,

        "question": query,

        "ground_truth": ground_truth,

        "generated_answer": generated_answer,

        "category": category,

        "difficulty": difficulty,

        "grounding_score":
            validation["similarity_score"],

        "confidence":
            validation["confidence"],

        "validation_status":
            validation["status"]

    })

# =========================
# SAVE CSV
# =========================

df = pd.DataFrame(results)

df.to_csv(

    "evaluation_results.csv",

    index=False

)

print(
    "Evaluation Complete"
)
import sys
import os
import json

# =========================
# FIX IMPORT PATH
# =========================

sys.path.append(

    os.path.abspath(

        os.path.join(

            os.path.dirname(__file__),
            ".."

        )
    )
)

# =========================
# IMPORT RAG MODULES
# =========================

from retrieval.hybrid_retriever import (

    load_chunks,
    load_faiss,
    load_models,
    initialize_bm25,
    advanced_hybrid_search,
    compress_context

)

from generator.generator_model import (

    load_llm,
    generate_response

)

# =========================
# SIMPLE CUSTOM METRICS
# =========================

def simple_faithfulness(response, context):

    response_words = set(

        response.lower().split()

    )

    context_words = set(

        context.lower().split()

    )

    overlap = len(

        response_words.intersection(context_words)

    )

    score = overlap / max(

        len(response_words),
        1

    )

    return round(score, 2)


def simple_relevancy(response, question):

    question_words = set(

        question.lower().split()

    )

    response_words = set(

        response.lower().split()

    )

    overlap = len(

        question_words.intersection(response_words)

    )

    score = overlap / max(

        len(question_words),
        1

    )

    return round(score, 2)

# =========================
# LOAD SYSTEM
# =========================

print("\n===================================")
print(" LOADING MEDICAL RAG SYSTEM ")
print("===================================\n")

chunks = load_chunks()

index = load_faiss()

embedding_model, reranker = load_models()

bm25 = initialize_bm25(chunks)

llm = load_llm()

print("\nSYSTEM LOADED SUCCESSFULLY\n")

# =========================
# LOAD DATASET
# =========================

DATASET_PATH = "../../data/qa_dataset.json"

with open(DATASET_PATH, "r", encoding="utf-8") as f:

    dataset = json.load(f)

print(f"\nLoaded {len(dataset)} QA pairs\n")

# =========================
# RUN EVALUATION
# =========================

for item in dataset[:5]:

    question = item["q"]

    ground_truth = item["a"]

    category = item["category"]

    difficulty = item["difficulty"]

    print("\n===================================")

    print(f"\nQUESTION: {question}")

    print(f"\nCATEGORY: {category}")

    print(f"\nDIFFICULTY: {difficulty}")

    # =========================
    # RETRIEVAL
    # =========================

    print("\nRetrieving medical context...\n")

    retrieved_chunks = advanced_hybrid_search(

        question,
        embedding_model,
        reranker,
        index,
        bm25,
        chunks

    )

    # =========================
    # CONTEXT
    # =========================

    context = compress_context(

        retrieved_chunks

    )

    # =========================
    # GENERATE RESPONSE
    # =========================

    print("\nGenerating response...\n")

    generated_answer = generate_response(

        llm,
        question,
        context

    )

    print("\nGENERATED ANSWER:\n")

    print(generated_answer)

    # =========================
    # CUSTOM METRICS
    # =========================

    faithfulness_score = simple_faithfulness(

        generated_answer,
        context

    )

    relevancy_score = simple_relevancy(

        generated_answer,
        question

    )

    # =========================
    # RESULTS
    # =========================

    print("\n===================================")

    print(" EVALUATION RESULTS ")

    print("===================================\n")

    print(

        f"Answer Relevancy Score : "
        f"{relevancy_score}"

    )

    print(

        f"Faithfulness Score : "
        f"{faithfulness_score}"

    )

    print("\n===================================\n")
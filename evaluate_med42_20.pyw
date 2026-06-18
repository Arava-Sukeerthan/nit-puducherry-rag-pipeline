import sys
import os
import json

sys.path.append(os.path.abspath("src"))

from retrieval.hybrid_retriever import (
    load_chunks,
    load_faiss_mrl,
    load_models_mrl,
    initialize_bm25
)

from retrieval.agentic_retriever import (
    run_agentic_retrieval
)

from generator.generator_model import (
    load_llm,
    generate_response
)

# =========================
# LOAD SYSTEM
# =========================

print("\nLoading System...\n")

chunks = load_chunks()
index = load_faiss_mrl()
embedding_model, reranker = load_models_mrl()
bm25 = initialize_bm25(chunks)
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
    print(f"\nRunning {sample['id']}")

    try:
        retrieval_output = run_agentic_retrieval(
            question,
            embedding_model,
            reranker,
            index,
            bm25,
            chunks
        )
        
        retrieval_time = retrieval_output["retrieval_time"]
        agent_iterations = retrieval_output["agent_iterations"]
        context = retrieval_output["context"]
        retrieved_chunks = retrieval_output["retrieved_chunks"]

        answer = generate_response(
            llm,
            question,
            context
        )

        results.append({
            "id": sample["id"],
            "question": question,
            "ground_truth": sample["a"],
            "generated_answer": answer,
            "retrieved_chunks": [
                chunk.page_content
                for chunk in retrieved_chunks[:5]
            ],
            "category": sample["category"],
            "difficulty": sample["difficulty"],
            "agent_iterations": agent_iterations,
            "retrieval_time": retrieval_time,
        })

        # SAVE AFTER EVERY QUESTION
        with open("src/outputs/evaluation_results_med42_20.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"Saved {sample['id']}")

    except Exception as e:
        print(f"Error: {e}")

# =========================
# SAVE RESULTS (FINAL)
# =========================

with open("src/outputs/evaluation_results_med42_20.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nEvaluation Results Saved")
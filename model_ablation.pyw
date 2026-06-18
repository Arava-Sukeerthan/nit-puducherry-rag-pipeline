import sys
import os
import json

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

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
    generate_response
)

# ====================================
# MODELS TO TEST
# ====================================

MODELS = [
    "meditron",
    # "gemma3"
]

# ====================================
# LOAD DATASET
# ====================================

with open("data/qa_dataset.json", "r") as f:
    dataset = json.load(f)

print(f"\nLoaded {len(dataset)} Questions")

# ====================================
# LOAD RETRIEVAL SYSTEM ONCE
# ====================================

print("\nLoading Retrieval System...\n")

chunks = load_chunks()
index = load_faiss()
embedding_model, reranker = load_models()
bm25 = initialize_bm25(chunks)

print("\nRetrieval System Ready\n")

# ====================================
# RUN MODEL ABLATION
# ====================================

for model_name in MODELS:
    print("\n")
    print("=" * 70)
    print(f"RUNNING MODEL: {model_name}")
    print("=" * 70)

    llm = load_llm(model_name) 

    # ==========================
    # CHECKPOINT LOADING
    # ==========================
    filename = model_name.replace(":", "_")
    save_path = f"src/outputs/{filename}_results.json"

    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            results = json.load(f)
        print(f"\nLoaded {len(results)} existing results")
    else:
        results = []

    completed_ids = set()
    for item in results:
        completed_ids.add(item["id"])

    # ==========================
    # EVALUATION LOOP
    # ==========================
    for i, sample in enumerate(dataset):
        
        # Skip if already processed in a previous run
        if sample["id"] in completed_ids:
            print(f"Skipping {sample['id']} (Already completed)")
            continue
            
        question = sample["q"]
        print(f"\n[{i+1}/{len(dataset)}] {sample['id']}")

        try:
            # ==========================
            # AGENTIC RETRIEVAL
            # ==========================
            agentic_output = run_agentic_retrieval(
                question,
                embedding_model,
                reranker,
                index,
                bm25,
                chunks
            )

            context = agentic_output["context"]
            retrieved_chunks = agentic_output["retrieved_chunks"]
            analysis = agentic_output["analysis"]

            # ==========================
            # GENERATION
            # ==========================
            answer = generate_response(
                llm,
                question,
                context
            )
            
            # CLEANED UP LOGIC HERE
            if answer is None:
                answer = "NO_RESPONSE"
            else:
                answer = str(answer).strip()
                if len(answer) == 0:
                    answer = "EMPTY_RESPONSE"

            # ==========================
            # SAVE RETRIEVED CHUNKS
            # ==========================
            retrieved_sources = []
            for chunk in retrieved_chunks[:5]:
                retrieved_sources.append({
                    "source_file": chunk.metadata.get("source_file", "Unknown"),
                    "page": chunk.metadata.get("page", "N/A"),
                    "content": chunk.page_content[:500]
                })

            # ==========================
            # STORE RESULT
            # ==========================
            results.append({
                "id": sample["id"],
                "question": question,
                "ground_truth": sample["a"],
                "generated_answer": answer,
                "category": sample.get("category", "Unknown"),
                "difficulty": sample.get("difficulty", "Unknown"),
                "question_types": analysis.get("question_types", []),
                "clinical_intents": analysis.get("clinical_intents", []),
                "medical_entities": analysis.get("medical_entities", []),
                "retrieved_chunks": retrieved_sources
            })
            
            # Save checkpoint after successful generation
            with open(save_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Checkpoint Saved ({len(results)})")

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "id": sample["id"],
                "question": question,
                "ground_truth": sample["a"],
                "generated_answer": f"ERROR: {str(e)}",
                "category": sample.get("category", "Unknown"),
                "difficulty": sample.get("difficulty", "Unknown")
            })
            
            # Save checkpoint even if there was an error
            with open(save_path, "w") as f:
                json.dump(results, f, indent=2)

    # ====================================
    # FINAL SAVE
    # ====================================
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved Final Results: {save_path}")

print("\nAblation Completed")
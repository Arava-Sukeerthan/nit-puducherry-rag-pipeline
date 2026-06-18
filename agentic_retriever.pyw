import time
from retrieval.reranker import rerank_documents
from agents.llm_query_understanding import analyze_query
from retrieval.hybrid_retriever import (
    advanced_hybrid_search,
    compress_context
)
from retrieval.evidence_fusion import fuse_retrieved_evidence
from memory.query_rewriter import rewrite_query

# =========================
# AGENTIC RETRIEVAL
# =========================

def run_agentic_retrieval(
    query,
    embedding_model,
    reranker,
    index,
    bm25,
    chunks
):
    # Initial Rewriting
    query = rewrite_query(query)
    retrieval_start = time.time()

    print("\nRewritten Query:", query)

    # =========================
    # QUERY UNDERSTANDING
    # =========================
    analysis = analyze_query(query)
    print("\n========== QUERY ANALYSIS ==========")
    print("Question Types:", analysis.get("question_types", []))
    print("Clinical Intents:", analysis.get("clinical_intents", []))
    print("Medical Entities:", analysis.get("medical_entities", []))
    
    agent_iterations = len(analysis.get("generated_subqueries", []))
    question_types = analysis.get("question_types", [])
    entities = analysis.get("medical_entities", [])
    subqueries = analysis.get("generated_subqueries", [query])

    # =========================
    # MULTI QUERY RETRIEVAL
    # =========================
    all_chunks = []
    for subquery in subqueries:
        retrieved = advanced_hybrid_search(
            subquery,
            embedding_model,
            reranker,
            index,
            bm25,
            chunks,
            question_types,
            entities
        )
        all_chunks.extend(retrieved)

    # =========================
    # REMOVE DUPLICATES
    # =========================
    unique_chunks = []
    seen = set()
    for chunk in all_chunks:
        text = chunk.page_content[:300]
        if text not in seen:
            unique_chunks.append(chunk)
            seen.add(text)

    print(f"\nTotal unique chunks after merge: {len(unique_chunks)}")

    # =========================
    # FINAL RERANK AGAINST ORIGINAL QUERY
    # =========================
    final_chunks = rerank_documents(
        query,           # original question
        unique_chunks,
        reranker,
        top_k=10        # pass best 15 to fusion
    )
    print(f"Final reranked chunks: {len(final_chunks)}")

    # =========================
    # EVIDENCE FUSION
    # =========================
    fused_chunks = fuse_retrieved_evidence(final_chunks)

    # =========================
    # CONTEXT COMPRESSION
    # =========================
    context = compress_context(fused_chunks)
    retrieval_end = time.time()

    retrieval_time = retrieval_end - retrieval_start
    print(f"\nRetrieval Time: {retrieval_time:.4f} sec")

    return {
        "retrieved_chunks": fused_chunks,
        "context": context,
        "analysis": analysis,
        "agent_iterations": agent_iterations,
        "rewritten_query": query,
        "retrieval_time": retrieval_time
    }
import time

from retrieval.hybrid_retriever import (
    advanced_hybrid_search,
    compress_context
)

from retrieval.evidence_fusion import (
    fuse_retrieved_evidence
)

def run_baseline_retrieval(
    query,
    embedding_model,
    reranker,
    index,
    bm25,
    chunks
):
    # Moved the timer start inside the function
    retrieval_start = time.time()
    
    retrieved_chunks = advanced_hybrid_search(
        query=query,
        embedding_model=embedding_model,
        reranker=reranker,
        index=index,
        bm25=bm25,
        chunks=chunks,
        question_types=[],
        entities=[]
    )

    fused_chunks = fuse_retrieved_evidence(
        retrieved_chunks
    )

    context = compress_context(
        fused_chunks
    )
    
    retrieval_end = time.time()

    retrieval_time = (
        retrieval_end -
        retrieval_start
    )

    print(
        f"\nRetrieval Time: {retrieval_time:.4f} sec"
    )

    return {
        "retrieved_chunks": fused_chunks,
        "context": context,
        "analysis": {
            "question_types": [],
            "medical_entities": [],
            "clinical_intents": []
        },
        "agent_iterations": 1,
        "retrieval_time": retrieval_time
    }
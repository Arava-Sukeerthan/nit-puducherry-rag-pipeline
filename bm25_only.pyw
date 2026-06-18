import time

from retrieval.hybrid_retriever import (
    bm25_search,
    compress_context
)

def run_bm25_retrieval(
    query,
    bm25,
    chunks
):

    retrieval_start = time.time()

    retrieved_chunks = bm25_search(
        query,
        bm25,
        chunks,
        top_k=10
    )

    context = compress_context(
        retrieved_chunks
    )

    retrieval_end = time.time()

    retrieval_time = (
        retrieval_end -
        retrieval_start
    )

    return {

        "retrieved_chunks":
            retrieved_chunks,

        "context":
            context,

        "agent_iterations":
            1,

        "retrieval_time":
            retrieval_time
    }
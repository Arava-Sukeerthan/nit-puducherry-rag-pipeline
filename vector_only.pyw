import time

from retrieval.hybrid_retriever import (
    vector_search,
    compress_context
)

def run_vector_retrieval(
    query,
    embedding_model,
    index,
    chunks
):

    retrieval_start = time.time()

    retrieved_chunks = vector_search(
        query,
        embedding_model,
        index,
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
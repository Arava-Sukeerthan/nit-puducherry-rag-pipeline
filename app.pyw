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
    generate_response,
    response_quality_check,
    format_response
)

# =========================
# INITIALIZE SYSTEM
# =========================

print("\n===================================")
print(" INITIALIZING MEDICAL RAG SYSTEM ")
print("===================================\n")

# LOAD CHUNKS
chunks = load_chunks()

# LOAD FAISS INDEX
index = load_faiss()

# LOAD EMBEDDING + RERANKER
embedding_model, reranker = load_models()

# INITIALIZE BM25
bm25 = initialize_bm25(chunks)

# LOAD LLM
llm = load_llm()

print("\n===================================")
print(" SYSTEM READY ")
print("===================================\n")


# =========================
# MAIN LOOP
# =========================

while True:

    print("\n-----------------------------------")
    
    query = input("Enter Medical Query (or type exit): ")

    # EXIT OPTION
    if query.lower() == "exit":

        print("\nShutting down Medical RAG System...\n")

        break

    try:

        # =========================
        # RETRIEVAL
        # =========================

        print("\n[INFO] Retrieving relevant medical chunks...\n")

        retrieved_chunks = advanced_hybrid_search(

            query,
            embedding_model,
            reranker,
            index,
            bm25,
            chunks

        )

        print(f"[INFO] Retrieved {len(retrieved_chunks)} chunks")

        # =========================
        # CONTEXT COMPRESSION
        # =========================

        context = compress_context(

            retrieved_chunks

        )

        # DEBUG CONTEXT
        print("\n===================================")
        print(" CONTEXT SENT TO LLM ")
        print("===================================\n")

        print(context[:3000])

        # =========================
        # GENERATE RESPONSE
        # =========================

        print("\n[INFO] Generating grounded medical response...\n")

        response = generate_response(

            llm,
            query,
            context

        )

        # =========================
        # CONFIDENCE CHECK
        # =========================

        confidence = response_quality_check(

            response

        )

        # =========================
        # FORMAT RESPONSE
        # =========================

        final_output = format_response(

            response,
            confidence

        )

        print(final_output)

        # =========================
        # SOURCE DOCUMENTS
        # =========================

        print("\n===================================")
        print(" SOURCE DOCUMENTS ")
        print("===================================\n")

        for i, chunk in enumerate(retrieved_chunks):

            print(f"\nSOURCE {i+1}")

            metadata = chunk.metadata

            source_file = metadata.get(

                "source_file",
                "Unknown File"

            )

            page = metadata.get(

                "page",
                "Unknown Page"

            )

            print(f"FILE : {source_file}")

            print(f"PAGE : {page}")

        print("\n-----------------------------------\n")

    except Exception as e:

        print("\n[ERROR] Something went wrong:\n")

        print(str(e))
from pathlib import Path
import pickle
import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from retrieval.reranker import load_reranker, rerank_documents

# =========================
# PROJECT ROOT
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "outputs"

# =========================
# FILE PATHS
# =========================
CHUNK_FILE = OUTPUT_PATH / "chunks.pkl"

FAISS_FILE = OUTPUT_PATH / "medical_faiss.index"

FAISS_FILE_MRL = OUTPUT_PATH / "medical_faiss_mrl.index"

EMBEDDING_FILE = OUTPUT_PATH / "embeddings.pkl"


# =========================
# LOAD CHUNKS
# =========================
def load_chunks():
    with open(CHUNK_FILE, "rb") as f:
        chunks = pickle.load(f)
    print(f"\nLoaded {len(chunks)} chunks")
    return chunks

# =========================
# LOAD FAISS
# =========================
def load_faiss():
    index = faiss.read_index(str(FAISS_FILE))
    print("\nFAISS Loaded")
    return index

# =========================
# LOAD MODELS
# =========================
# =========================
# LOAD MODELS (BGE)
# =========================

def load_models():

    print("\nLoading Embedding Model...\n")

    embedding_model = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device="cuda"
    )

    print("Embedding Model Loaded")

    reranker = load_reranker()

    return embedding_model, reranker
def load_models_mrl():

    print("\nLoading MRL Embedding Model...\n")

    embedding_model = SentenceTransformer(
        "tomaarsen/mpnet-base-nli-matryoshka",
        device="cuda"
    )

    print("MRL Embedding Model Loaded")

    reranker = load_reranker()

    return embedding_model, reranker
    # =========================
    # LOAD RERANKER
    # =========================
    reranker = load_reranker()
    return embedding_model, reranker


def load_faiss_mrl():

    index = faiss.read_index(
        str(FAISS_FILE_MRL)
    )

    print("\nMRL FAISS Loaded")

    return index

# =========================
# INITIALIZE BM25
# =========================
def initialize_bm25(chunks):
    corpus = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(corpus)
    print("\nBM25 Initialized")
    return bm25

# =========================
# QUERY EXPANSION
# =========================
def expand_query(query):
    query_lower = query.lower()
    expansions = [query]  # always keep original first

    # Only add domain prefix if not already domain-specific
    domain_terms = ["cancer", "tumor", "oncology", "chemotherapy", 
                    "carcinoma", "metastasis", "biopsy"]
    if not any(term in query_lower for term in domain_terms):
        expansions.append(f"oncology {query}")

    return expansions

# =========================
# VECTOR SEARCH
# =========================
def vector_search(query, model, index, chunks, top_k=5):
    embedding = model.encode([query], normalize_embeddings=True)
    distances, indices = index.search(np.array(embedding), top_k)
    results = []
    
    for idx in indices[0]:
        if idx < len(chunks):
            results.append(chunks[idx])
            
    return results

# =========================
# BM25 SEARCH
# =========================
def bm25_search(query, bm25, chunks, top_k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append(chunks[idx])
        
    return results

# =========================
# RECIPROCAL RANK FUSION
# =========================
def reciprocal_rank_fusion(vector_results, keyword_results):
    combined = vector_results + keyword_results
    unique = []
    seen = set()
    
    for chunk in combined:
        text = chunk.page_content
        if text not in seen:
            unique.append(chunk)
            seen.add(text)
            
    return unique

# =========================
# CONTEXT COMPRESSION
# =========================
def compress_context(chunks, max_chars=8000):
    context = ""
    for chunk in chunks:
        if len(context) + len(chunk.page_content) < max_chars:
            context += "\n\n" + chunk.page_content
    return context

# =========================
# ADVANCED HYBRID SEARCH
# =========================
def advanced_hybrid_search(
    query,
    embedding_model,
    reranker,
    index,
    bm25,
    chunks,
    question_types=None,
    entities=None
):
    if question_types is None:
        question_types = []

    if entities is None:
        entities = []

    print("\nRunning Hybrid Retrieval...\n")

    # =========================
    # MULTI QUERY SEARCH
    # =========================
    expanded_queries = expand_query(query)

    vector_results = []
    keyword_results = []

    for q in expanded_queries:
        vector_results.extend(vector_search(q, embedding_model, index, chunks, top_k=20))
        keyword_results.extend(bm25_search(q, bm25, chunks, top_k=20))

    # =========================
    # HYBRID FUSION
    # =========================
    fused_results = reciprocal_rank_fusion(vector_results, keyword_results)
    print(f"\nFused Results: {len(fused_results)}")

    # =========================
    # RERANKING
    # =========================
    reranked_chunks = rerank_documents(query, fused_results, reranker, top_k=10)
    print(f"\nReranked Results: {len(reranked_chunks)}")

    # =========================
    # METADATA BOOSTING
    # =========================
    boosted_results = []
    query_lower = query.lower()

    for rank, chunk in enumerate(reranked_chunks):
        score = 2.0 / (rank + 1)
        chunk_type = chunk.metadata.get("question_type", "GENERAL")

        # Question Type Boost
        if chunk_type in question_types:
            score += 1.00

        # Entity Boost
        chunk_entities = chunk.metadata.get("entities", [])
        for entity in entities:
            entity_name = str(entity).lower()
            if any(entity_name in str(e).lower() for e in chunk_entities):
                score += 0.75

        # Query Keyword Match
        if chunk_type.lower() in query_lower:
            score += 0.10

        boosted_results.append((score, chunk))

    # =========================
    # FINAL SORT
    # =========================
    boosted_results.sort(key=lambda x: x[0], reverse=True)
    
    final_chunks = [chunk for score, chunk in boosted_results[:10]]
    print(f"\nFinal Retrieved Chunks: {len(final_chunks)}")

    return final_chunks


# =========================
# MAIN TEST
# =========================
if __name__ == "__main__":
    chunks = load_chunks()
    index = load_faiss()
    embedding_model, reranker = load_models()
    bm25 = initialize_bm25(chunks)

    while True:
        query = input("\nEnter Medical Query (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        # Note: You can pass a list to question_types here to test the new logic
        # Example: question_types=["TREATMENT", "DIAGNOSIS"]
        results = advanced_hybrid_search(
            query,
            embedding_model,
            reranker,
            index,
            bm25,
            chunks,
            question_types=[] 
        )

        print("\nTOP RETRIEVED RESULTS:\n")
        for i, chunk in enumerate(results):
            print(f"\nRESULT {i+1}")
            print("-" * 50)
            print(chunk.page_content[:1000])
            print("\nSOURCE:")
            print(chunk.metadata)

        compressed_context = compress_context(results)
        print("\nCOMPRESSED CONTEXT READY\n")
        print(compressed_context[:1500])
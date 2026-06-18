import os
import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer

MEMORY_INDEX = "src/memory/memory.index"
MEMORY_META = "src/memory/memory_metadata.pkl"

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cuda"
)

def initialize_memory():
    dim = 384
    index = faiss.IndexFlatIP(dim)
    
    faiss.write_index(index, MEMORY_INDEX)
    
    with open(MEMORY_META, "wb") as f:
        pickle.dump([], f)

def add_memory(query, answer, entities, question_type):
    if not os.path.exists(MEMORY_INDEX):
        initialize_memory()

    if not os.path.exists(MEMORY_META):
        initialize_memory()

    index = faiss.read_index(MEMORY_INDEX)

    with open(MEMORY_META, "rb") as f:
        metadata = pickle.load(f)

    # FIXED: Check for duplicates BEFORE adding to FAISS to prevent mismatched lengths
    for item in metadata:
        if item["query"].lower() == query.lower():
            print("Duplicate memory skipped")
            return

    embedding = model.encode(query, normalize_embeddings=True)
    embedding = np.array([embedding]).astype("float32")
    
    index.add(embedding)

    # FIXED: Indented the dictionary keys properly inside the append function
    metadata.append({
        "query": query,
        "answer": answer,
        "entities": entities,
        "question_type": question_type,
        "importance": 1,
        "timestamp": len(metadata)
    })

    faiss.write_index(index, MEMORY_INDEX)

    with open(MEMORY_META, "wb") as f:
        pickle.dump(metadata, f)

def retrieve_memory(query, top_k=2):
    if not os.path.exists(MEMORY_INDEX):
        return []

    if not os.path.exists(MEMORY_META):
        return []

    index = faiss.read_index(MEMORY_INDEX)

    with open(MEMORY_META, "rb") as f:
        metadata = pickle.load(f)

    if len(metadata) == 0:
        return []

    query_embedding = model.encode(query, normalize_embeddings=True)
    query_embedding = np.array([query_embedding]).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    memories = []

    # FIXED: Indented the for loop and its contents properly inside the function
    for score, idx in zip(distances[0], indices[0]):
        if idx >= len(metadata):
            continue

        item = metadata[idx]

        importance = item.get(
            "importance",
            1
        )

        rank_score = (
            float(score) * 0.8
        ) + (
            importance * 0.2
        )

        item["rank_score"] = rank_score

        memories.append(item)
        
    # FIXED: Indented sorting outside the loop for efficiency
    memories.sort(
        key=lambda x: x["rank_score"],
        reverse=True
    )

    # FIXED: Aligned return to execute AFTER the loop and sorting finishes
    return memories[:top_k]
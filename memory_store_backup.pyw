import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer

MEMORY_INDEX = "src/memory/memory.index"
MEMORY_META = "src/memory/memory_metadata.pkl"

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

def initialize_memory():

    dim = 384

    index = faiss.IndexFlatIP(
        dim
    )

    faiss.write_index(
        index,
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "wb"
    ) as f:

        pickle.dump(
            [],
            f
        )
def add_memory(
    query,
    answer,
    entities,
    question_type
):

    index = faiss.read_index(
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "rb"
    ) as f:

        metadata = pickle.load(f)

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    embedding = np.array(
        [embedding]
    ).astype("float32")

    index.add(
        embedding
    )

    metadata.append({

        "query": query,

        "answer": answer,

        "entities": entities,

        "question_type": question_type

    })

    faiss.write_index(
        index,
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "wb"
    ) as f:

        pickle.dump(
            metadata,
            f
        )
def add_memory(
    query,
    answer,
    entities,
    question_type
):

    index = faiss.read_index(
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "rb"
    ) as f:

        metadata = pickle.load(f)

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    embedding = np.array(
        [embedding]
    ).astype("float32")

    index.add(
        embedding
    )

    metadata.append({

        "query": query,

        "answer": answer,

        "entities": entities,

        "question_type": question_type

    })

    faiss.write_index(
        index,
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "wb"
    ) as f:

        pickle.dump(
            metadata,
            f
        )
def retrieve_memory(
    query,
    top_k=3
):

    index = faiss.read_index(
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "rb"
    ) as f:

        metadata = pickle.load(f)

    if len(metadata) == 0:

        return []

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    query_embedding = np.array(
        [query_embedding]
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    memories = []

    for idx in indices[0]:

        if idx < len(metadata):

            memories.append(
                metadata[idx]
            )

    return memories
def retrieve_memory(
    query,
    top_k=2
):

    index = faiss.read_index(
        MEMORY_INDEX
    )

    with open(
        MEMORY_META,
        "rb"
    ) as f:

        metadata = pickle.load(f)

    if len(metadata) == 0:

        return []

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    query_embedding = np.array(
        [query_embedding]
    ).astype("float32")

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    memories = []

    for idx in indices[0]:

        if idx < len(metadata):

            memories.append(
                metadata[idx]
            )

    return memories
from pathlib import Path
import pickle
import faiss
import numpy as np

# =========================
# PATHS
# =========================

OUTPUT_PATH = Path("src/outputs").resolve()

EMBEDDING_FILE = OUTPUT_PATH / "embeddings_mrl.pkl"

FAISS_FILE = OUTPUT_PATH / "medical_faiss_mrl.index"

# =========================
# LOAD EMBEDDINGS
# =========================

def load_embeddings():

    with open(EMBEDDING_FILE, "rb") as f:

        embeddings = pickle.load(f)

    print(f"\nLoaded embeddings: {embeddings.shape}")

    return embeddings


# =========================
# CREATE FAISS INDEX
# =========================

def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    print(f"\nFAISS index created")

    print(f"Total vectors indexed: {index.ntotal}")

    return index


# =========================
# SAVE INDEX
# =========================

def save_index(index):

    faiss.write_index(index, str(FAISS_FILE))

    print(f"\nFAISS index saved at: {FAISS_FILE}")


# =========================
# MAIN
# =========================

if __name__ == "__main__":

    embeddings = load_embeddings()

    index = create_faiss_index(embeddings)

    save_index(index)
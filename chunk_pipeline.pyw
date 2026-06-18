import sys
import os

sys.path.append(os.path.abspath("src"))

from pathlib import Path
from typing import List
import pickle

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agents.question_type_agent import classify_question_type
from agents.entity_agent import extract_medical_entities


# =========================
# CONFIG
# =========================

DATA_PATH = Path("data").resolve()
OUTPUT_PATH = Path("src/outputs").resolve()
CHUNK_FILE = OUTPUT_PATH / "chunks.pkl"

CHUNK_SIZE = 350
CHUNK_OVERLAP = 40


# =========================
# LOAD DOCUMENTS
# =========================

def load_documents() -> List[Document]:
    documents = []
    pdf_files = list(DATA_PATH.glob("*.pdf"))

    print(f"\nFound {len(pdf_files)} PDF files\n")

    for pdf_file in pdf_files:
        try:
            print(f"Loading: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()

            # Add source metadata
            for doc in docs:
                doc.metadata["source_file"] = pdf_file.name

            documents.extend(docs)
        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    print(f"\nTotal Pages Loaded: {len(documents)}")
    return documents


# =========================
# CLEAN TEXT
# =========================

def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    text = " ".join(text.split())
    return text


# =========================
# CHUNKING PIPELINE
# =========================

def create_chunks(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    cleaned_docs = []
    for doc in documents:
        cleaned_text = clean_text(doc.page_content)
        cleaned_docs.append(
            Document(
                page_content=cleaned_text,
                metadata=doc.metadata
            )
        )

    # ADDED MISSING LINE: You need to define 'chunks' before looping through it!
    chunks = splitter.split_documents(cleaned_docs)

    # =========================
    # CHUNK ENRICHMENT
    # =========================
    
    # FIXED INDENTATION HERE
    for chunk in chunks:
        chunk.metadata["question_type"] = classify_question_type(chunk.page_content)
        
        entities = extract_medical_entities(chunk.page_content[:1000])
        chunk.metadata["entities"] = [e["text"] for e in entities]
        
        chunk.metadata["summary"] = chunk.page_content[:300]

    print(f"\nTotal Chunks Created: {len(chunks)}")
    print("\nChunk Enrichment Complete")

    return chunks


# =========================
# SAVE CHUNKS
# =========================

def save_chunks(chunks: List[Document]):
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    with open(CHUNK_FILE, "wb") as f:
        pickle.dump(chunks, f)
    print(f"\nChunks saved to: {CHUNK_FILE}")


# =========================
# LOAD SAVED CHUNKS
# =========================

def load_saved_chunks():
    with open(CHUNK_FILE, "rb") as f:
        chunks = pickle.load(f)
    print(f"\nLoaded {len(chunks)} chunks from disk")
    return chunks


# =========================
# MAIN PIPELINE
# =========================

if __name__ == "__main__":
    docs = load_documents()
    chunks = create_chunks(docs)
    save_chunks(chunks)

    print("\nSAMPLE CHUNK:\n")
    print(chunks[0].page_content)
    print("\nMETADATA:\n")
    print(chunks[0].metadata)
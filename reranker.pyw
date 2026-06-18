from sentence_transformers import CrossEncoder

# =========================
# LOAD RERANKER
# =========================

def load_reranker():
    print("\nLoading Reranker...\n")
    reranker = CrossEncoder(
        "BAAI/bge-reranker-large",
        device="cuda"
    )
    print("Reranker Loaded")
    return reranker

# =========================
# RERANK DOCUMENTS
# =========================

def rerank_documents(
    query,
    retrieved_chunks,
    reranker,
    question_types=None,
    entities=None,
    top_k=5
):
    if len(retrieved_chunks) == 0:
        return []

    if question_types is None:
        question_types = []

    if entities is None:
        entities = []

    # =========================
    # QUERY CHUNK PAIRS
    # =========================
    pairs = []
    for chunk in retrieved_chunks:
        pairs.append(
            [
                query,
                chunk.page_content[:512]
            ]
        )

    # =========================
    # CROSS ENCODER SCORES
    # =========================
    scores = reranker.predict(pairs)

    # =========================
    # QUESTION TYPE KEYWORDS
    # =========================
    QUESTION_TYPE_KEYWORDS = {
        "TREATMENT": [
            "treatment",
            "therapy",
            "management",
            "drug",
            "surgery"
        ],
        "DIAGNOSIS": [
            "diagnosis",
            "screening",
            "biopsy",
            "detection"
        ],
        "RADIOLOGY": [
            "mri",
            "ct",
            "xray",
            "scan"
        ],
        "SCREENING": [
            "screening",
            "abcd",
            "criteria",
            "assessment"
        ]
    }

    # =========================
    # MEDICAL BOOSTING
    # =========================
    scored_chunks = []
    for chunk, score in zip(retrieved_chunks, scores):
        bonus = 0
        text = chunk.page_content.lower()

        # -------------------------
        # Question Type Boost
        # -------------------------
        for qtype in question_types:
            keywords = QUESTION_TYPE_KEYWORDS.get(qtype, [])
            if any(keyword in text for keyword in keywords):
                bonus += 0.50

        # -------------------------
        # Entity Boost
        # -------------------------
        for entity in entities:
            entity_text = str(entity).lower()
            if entity_text in text:
                bonus += 0.40

        final_score = float(score) + bonus
        scored_chunks.append((chunk, final_score))

    # =========================
    # SORT
    # =========================
    scored_chunks.sort(
        key=lambda x: x[1],
        reverse=True
    )

    final_chunks = [
        chunk for chunk, score in scored_chunks[:top_k]
    ]

    return final_chunks
from sentence_transformers import (
    SentenceTransformer,
    util
)

import numpy as np

# =========================
# LOAD DETECTOR MODEL
# =========================

print(

    "\nLoading Hallucination Detector...\n"

)

hallucination_model = SentenceTransformer(

    "sentence-transformers/all-MiniLM-L6-v2"

)

print(

    "Hallucination Detector Ready"

)

# =========================
# DETECT HALLUCINATION
# =========================

def detect_hallucination(

    response,
    context

):

    # =========================
    # CLEAN INPUTS
    # =========================

    response = response.strip()

    context = context.strip()

    # =========================
    # GENERATE EMBEDDINGS
    # =========================

    response_embedding = hallucination_model.encode(

        response,

        convert_to_tensor=True

    )

    context_embedding = hallucination_model.encode(

        context,

        convert_to_tensor=True

    )

    # =========================
    # SEMANTIC SIMILARITY
    # =========================

    similarity = util.cos_sim(

        response_embedding,
        context_embedding

    ).item()

    similarity = round(

        float(similarity),
        4

    )

    # =========================
    # CONFIDENCE LEVELS
    # =========================

    if similarity >= 0.75:

        confidence = "HIGH"

        status = "Grounded"

    elif similarity >= 0.55:

        confidence = "MEDIUM"

        status = "Partially Grounded"

    else:

        confidence = "LOW"

        status = "Potential Hallucination"

    # =========================
    # RETURN RESULTS
    # =========================

    return {

        "similarity_score": similarity,

        "confidence": confidence,

        "status": status

    }
from agents.question_type_agent import (
    classify_question_type
)

from agents.entity_agent import (
    extract_medical_entities
)

# =========================
# CHUNK ENRICHMENT
# =========================

def enrich_chunk(

    chunk_text,
    source_file,
    page

):

    # =========================
    # QUESTION TYPE
    # =========================

    question_types = (

        classify_question_type(

            chunk_text

        )

    )

    # =========================
    # ENTITY EXTRACTION
    # =========================

    entities = (

        extract_medical_entities(

            chunk_text

        )

    )

    # =========================
    # SUMMARY
    # =========================

    summary = (

        chunk_text[:300]

    )

    # =========================
    # METADATA
    # =========================

    metadata = {

        "source_file":
        source_file,

        "page":
        page,

        "question_type":
        question_types,

        "entities":
        entities,

        "summary":
        summary

    }

    return metadata
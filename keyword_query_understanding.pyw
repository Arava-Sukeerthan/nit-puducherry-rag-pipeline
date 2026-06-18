from agents.intent_agent import (

    detect_clinical_intents

)

from agents.entity_agent import (

    extract_medical_entities

)

from agents.decomposition_agent import (

    generate_subqueries

)

from agents.retrieval_planner import (
    build_retrieval_plan
)
from agents.question_type_agent import (
    classify_question_type
)


# =========================
# MAIN AGENTIC PIPELINE
# =========================

def run_query_understanding_pipeline(

    query

):

    # =========================
    # INTENT DETECTION
    # =========================

    intents = detect_clinical_intents(

        query

    )
    question_type = classify_question_type(
        query
    )
    question_types = [
        question_type
    ]

    # =========================
    # ENTITY EXTRACTION
    # =========================

    entities = extract_medical_entities(

        query

    )

    # =========================
    # SUBQUERY GENERATION
    # =========================

    subqueries = generate_subqueries(

        query,
        intents,
        entities

    )

    # =========================
    # RETRIEVAL STRATEGY
    # =========================

    retrieval_plan = build_retrieval_plan(
        question_types,
        entities

    )

    # =========================
    # RETURN STRUCTURED OUTPUT
    # =========================

    return {

        "clinical_intents": intents,
        "question_types": question_types,

        "medical_entities": entities,

        "generated_subqueries": subqueries,

        "retrieval_plan": retrieval_plan,
        "agent_version": "Clinical Agent v2"

    }
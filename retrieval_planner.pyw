# =========================
# RETRIEVAL PLANNER
# =========================

def build_retrieval_plan(

    question_types,
    entities

):

    plan = {

        "dense_retrieval": True,

        "sparse_retrieval": True,

        "image_retrieval": False,

        "evidence_needed": 10,

        "question_types": question_types,

        "entities": entities

    }

    # =========================
    # RADIOLOGY
    # =========================

    if "RADIOLOGY" in question_types:

        plan["image_retrieval"] = True

    return plan
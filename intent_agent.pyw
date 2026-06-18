def detect_clinical_intents(query):

    query = query.lower()

    intent_map = {

        "DIAGNOSIS": [
            "diagnosis", "diagnose", "detect",
            "identify", "symptom"
        ],

        "TREATMENT": [
            "treatment", "therapy",
            "management", "drug"
        ],

        "PROGNOSIS": [
            "survival", "outcome",
            "prognosis"
        ],

        "RADIOLOGY": [
            "mri", "ct", "scan",
            "xray", "imaging"
        ],

        "ANATOMY": [
            "anatomy", "structure",
            "location"
        ],

        "PATHOLOGY": [
            "pathology",
            "histology",
            "biopsy"
        ],

        "SCREENING": [
            "screening",
            "abcd",
            "criteria"
        ]
    }

    detected = []

    for intent, keywords in intent_map.items():

        if any(k in query for k in keywords):

            detected.append(intent)

    if not detected:

        detected.append(
            "GENERAL_MEDICAL_REASONING"
        )

    return detected
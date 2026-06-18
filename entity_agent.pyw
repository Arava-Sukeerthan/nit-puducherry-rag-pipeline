import spacy

nlp = spacy.load("en_core_sci_sm")

def extract_medical_entities(query):

    doc = nlp(query)

    entities = []

    for ent in doc.ents:

        entity_type = "MEDICAL_CONCEPT"

        text = ent.text.lower()

        if "cancer" in text:

            entity_type = "DISEASE"

        elif "mri" in text or "ct" in text:

            entity_type = "RADIOLOGY"

        elif "abcd" in text:

            entity_type = "SCREENING_RULE"

        entities.append({

            "text": ent.text,

            "entity_type": entity_type

        })

    if not entities:

        entities.append({

            "text": query,

            "entity_type": "UNKNOWN"

        })

    return entities
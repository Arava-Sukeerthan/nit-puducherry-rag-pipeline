def generate_subqueries(query, intents, entities):
    subqueries = []

    for entity in entities:
        text = entity["text"]
        entity_type = entity["entity_type"]

        if entity_type == "DISEASE":
            subqueries.extend([
                f"{text} risk factors",
                f"{text} pathology",
                f"{text} diagnosis",
                f"{text} treatment",
                f"{text} prognosis"
            ])
        elif entity_type == "SCREENING_RULE":
            subqueries.extend([
                f"{text} screening criteria",
                f"{text} clinical significance",
                f"{text} melanoma assessment",
                f"{text} diagnostic application"
            ])
        elif entity_type == "RADIOLOGY":
            subqueries.extend([
                f"{text} imaging findings",
                f"{text} interpretation",
                f"{text} diagnostic value"
            ])
        else:
            subqueries.append(text)

    # Fixed syntax and logic: deduplicate first, then grab the top 3
    return list(set(subqueries))[:3]
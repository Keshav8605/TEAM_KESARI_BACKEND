def explain_confidence(confidence: float, evidence_count: int) -> list:
    """
    Explains why a diagnosis has a given confidence score.
    Aligns with calibrated differential scores (modest absolute values).
    """
    notes = []

    if confidence >= 0.28:
        level = "high"
    elif confidence >= 0.20:
        level = "medium"
    else:
        level = "low"

    if level == "high":
        notes.append("Ranked highest among retrieved MedlinePlus-linked candidates for this case")
        notes.append("Still one of several plausible entities—retrieval is not diagnostic proof")

    elif level == "medium":
        notes.append("Moderate overlap with retrieved literature snippets vs other differentials")
        notes.append("Further clinical data would change relative ranking")

    else:
        notes.append("Lower rank in this retrieval set; overlap may be nonspecific")
        notes.append("Use as a prompt to rule in/out with exam and testing")

    notes.append(f"Evidence snippets used: {evidence_count}")

    return notes

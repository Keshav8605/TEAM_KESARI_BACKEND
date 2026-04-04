from collections import defaultdict
import math


def _calibrate_differential_confidences(raw_normalized: list[float]) -> list[float]:
    """
    Blend uniform + small RAG signal so no differential looks like a definitive verdict.
    Top probability is usually ~0.30–0.36 with several viable alternatives.
    """
    n = len(raw_normalized)
    if n == 0:
        return []
    if n == 1:
        x = raw_normalized[0]
        c = 0.22 + 0.10 * min(1.0, math.sqrt(max(x, 0.0)))
        return [round(min(0.34, max(0.18, c)), 2)]

    u = 1.0 / n
    pert = 0.11
    blended = [
        (1.0 - pert) * u + pert * max(0.0, raw_normalized[i])
        for i in range(n)
    ]
    s = sum(blended)
    if s <= 0:
        blended = [u] * n
    else:
        blended = [x / s for x in blended]

    # Indistinguishable RAG weights → flat differential (avoid fake front-runner)
    if max(blended) - min(blended) < 1e-5:
        blended = [u] * n
    else:
        cap_top = 0.36
        for _ in range(n + 3):
            if blended[0] <= cap_top + 1e-9:
                break
            excess = blended[0] - cap_top
            blended[0] = cap_top
            if n > 1:
                share = excess / (n - 1)
                for i in range(1, n):
                    blended[i] += share

    out = [round(x, 2) for x in blended]
    diff = round(1.0 - sum(out), 2)
    out[-1] = round(out[-1] + diff, 2)
    out[-1] = max(0.05, out[-1])
    return out


def generate_differential_diagnosis(evidence_chunks, max_diagnoses=5):
    """
    Generate ranked diagnoses with smooth confidence distribution.
    """

    disease_score = defaultdict(float)
    disease_evidence = defaultdict(list)
    disease_urls = defaultdict(set)

    # Aggregate scores
    for item in evidence_chunks:
        disease = item["disease"]

        # distance-weighted score
        score = 1 / (1 + item["score"])
        disease_score[disease] += score

        # Store evidence with source info together
        disease_evidence[disease].append({
            "text": item["text"],
            "url": item["url"],
            "source": item.get("source", "MedlinePlus")
        })
        disease_urls[disease].add(item["url"])

    if not disease_score:
        return [{
            "diagnosis": "Insufficient evidence",
            "confidence": 0.0,
            "evidence_text": [],
            "sources": [],
            "note": "No relevant medical evidence retrieved"
        }]

    # Rank diseases
    ranked = sorted(
        disease_score.items(),
        key=lambda x: x[1],
        reverse=True
    )[:max_diagnoses]

    # Total score for normalization (relative weights among retrieved candidates)
    total_score = sum(score for _, score in ranked)
    raw_norm = [score / total_score for _, score in ranked]
    calibrated = _calibrate_differential_confidences(raw_norm)

    results = []
    for idx, (disease, score) in enumerate(ranked):
        confidence = calibrated[idx] if idx < len(calibrated) else round(1.0 / len(ranked), 2)

        results.append({
            "diagnosis": disease,
            "confidence": confidence,
            "evidence": disease_evidence[disease],  # Return all evidence with paired sources
            "sources": list(disease_urls[disease])  # Keep for backward compatibility
        })

    return results

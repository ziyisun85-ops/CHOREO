"""Deterministic prompt-only planning for explicitly supplied phrase vocabularies."""


def plan_phrases(prompt, lexicon):
    clauses = [part.strip().rstrip(".").lower() for part in prompt.split(", then ")]
    normalized = {key.strip().lower(): value for key, value in lexicon.items()}
    unknown = [part for part in clauses if part not in normalized]
    if unknown:
        raise ValueError(f"Unrecognized action phrases: {unknown}")
    return [normalized[part] for part in clauses]

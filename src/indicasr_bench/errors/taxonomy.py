"""Error taxonomy: the closed set of categories the LLM must choose from.

A CLOSED taxonomy is deliberate: free-form LLM labels drift ("named entity",
"proper noun", "name error" would all appear), making aggregation
meaningless. The categorizer validates every label against this set and
retries/repairs anything outside it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# Category -> definition shown to the LLM (single source of truth for the prompt).
ERROR_CATEGORIES: dict[str, str] = {
    "word_boundary": (
        "Words wrongly split or merged; the letters are roughly right but "
        "segmentation differs (e.g. 'जारहा' vs 'जा रहा')."
    ),
    "named_entity": (
        "A person, place, organization, or brand name transcribed wrong."
    ),
    "technical_term": (
        "Domain-specific or rare vocabulary (scientific, legal, medical) "
        "misrecognized as a common word."
    ),
    "matra_diacritic": (
        "Indic vowel sign (matra), nukta, anusvara/visarga, or halant error — "
        "the consonant skeleton is right but diacritics differ "
        "(e.g. 'किताब' vs 'कीताब')."
    ),
    "transliteration_script": (
        "Content recognized but rendered in the wrong script (e.g. Hindi "
        "audio transcribed in Latin letters, or vice versa)."
    ),
    "code_switch": (
        "An embedded foreign-language word (usually English inside an Indic "
        "sentence) dropped, translated, or mangled."
    ),
    "number_format": (
        "Numbers rendered in a different but equivalent form (digits vs "
        "words, '2' vs 'दो') or numerically wrong."
    ),
    "phonetic_confusion": (
        "Acoustically similar substitution — aspirated/unaspirated, "
        "retroflex/dental, similar vowels — often accent-related "
        "(e.g. 'काल' vs 'खाल')."
    ),
    "omission": "Reference words entirely missing from the hypothesis.",
    "insertion_hallucination": (
        "Hypothesis contains words with no basis in the reference (including "
        "repeated/looping output)."
    ),
    "morphological": (
        "Right stem, wrong inflection — case ending, gender agreement, "
        "verb form (e.g. 'जाता' vs 'जाती')."
    ),
    "other": "Does not fit any category above.",
}


class ClassifiedError(BaseModel):
    """One classified error span (the LLM's output unit)."""

    span_index: int = Field(ge=0)
    category: str
    # Model's one-line reasoning; kept for auditability, not aggregated.
    rationale: str = ""


class SpanClassification(BaseModel):
    """The JSON object the LLM must return for one batch of spans."""

    classifications: list[ClassifiedError]

"""Text scoring for the local pretrained demo."""

import unicodedata

from stt import distance


def punctuation_ignored_counts(reference, prediction):
    """Return edit and reference counts after removing Unicode punctuation."""
    reference = without_punctuation(reference)
    prediction = without_punctuation(prediction)
    return distance(reference, prediction), len(reference)


def without_punctuation(text):
    return "".join(char for char in text if not unicodedata.category(char).startswith("P"))

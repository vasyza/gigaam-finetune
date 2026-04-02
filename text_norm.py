"""
Shared text normalization for GigaAM RNNT (34-char Russian vocabulary).
Used by data prep, training, and inference so train/val/realtime stay aligned.
"""

# GigaAM v3 RNNT character vocabulary (space + 33 letters)
GIGAAM_VOCAB = tuple(" абвгдежзийклмнопрстуфхцчшщъыьэюя")
GIGAAM_VOCAB_SET = set(GIGAAM_VOCAB)


def normalize_text(text: str) -> str:
    """Map text to GigaAM's vocabulary; collapse whitespace."""
    if not text:
        return ""
    text = text.lower().strip()
    text = text.replace("ё", "е")
    text = text.replace("-", " ")
    text = "".join(c for c in text if c in GIGAAM_VOCAB_SET)
    text = " ".join(text.split())
    return text.strip()

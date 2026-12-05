import re
import numpy as np


def clean_text(text: str) -> str:
    """Same normalization used during training (PREPROCESSING.ipynb)."""
    text = text.lower()
    text = re.sub(r"&quot;|&#39;|&amp;|&lt;|&gt;", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_sequence(text: str, word_index: dict, vocab_size: int, max_length: int) -> np.ndarray:
    """Clean, integer-encode (with <OOV>=1), and post-pad one article."""
    words = clean_text(text).split()
    oov_id = word_index.get("<OOV>", 1)

    seq = []
    for w in words[:max_length]:
        idx = word_index.get(w, oov_id)
        seq.append(idx if idx < vocab_size else oov_id)

    seq += [0] * (max_length - len(seq))
    return np.array([seq], dtype="int32")

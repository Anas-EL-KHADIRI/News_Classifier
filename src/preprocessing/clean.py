import re
from tensorflow.keras.preprocessing.sequence import pad_sequences


def clean_text(text: str) -> str:
    """Same normalization used during training (PREPROCESSING.ipynb)."""
    text = text.lower()
    text = re.sub(r"&quot;|&#39;|&amp;|&lt;|&gt;", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_sequence(text: str, tokenizer, max_length: int):
    """Clean, tokenize, and pad one article for model inference."""
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    return pad_sequences(seq, maxlen=max_length, padding="post", truncating="post")

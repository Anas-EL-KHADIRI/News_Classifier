import json
import os
import sys
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import streamlit as st

# Allow importing from src/
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.preprocessing.clean import clean_text, prepare_sequence

st.set_page_config(page_title="AG News Classifier", page_icon="📰", layout="centered")


@st.cache_resource
def load_artifacts():
    import tensorflow as tf

    model = tf.keras.models.load_model(
        ROOT / "models/keras_lstm/best_keras_lstm.keras",
        compile=False,
    )
    with open(ROOT / "data/processed/tokenizer.json", "r", encoding="utf-8") as f:
        tok_data = json.load(f)
    word_index = json.loads(tok_data["config"]["word_index"])

    with open(ROOT / "data/processed/config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    return model, word_index, config


st.title("📰 AG News Article Classifier")
st.write("Classify news articles into **World**, **Sports**, **Business**, or **Sci/Tech** using our **Keras Embedding + LSTM** model (91.74% test accuracy).")

# Load model and tokenizer (cached after first run)
try:
    with st.spinner("Loading LSTM model (first run takes ~15 seconds)..."):
        model, word_index, config = load_artifacts()
except Exception as e:
    st.error(f"Could not load model or tokenizer files: {e}")
    st.stop()

# Choose input mode: type or upload .txt
mode = st.radio("Input method:", ["Type or paste an article", "Upload a .txt file"], horizontal=True)

article_text = ""
if mode == "Type or paste an article":
    article_text = st.text_area(
        "News article text:",
        height=160,
        placeholder="Example: Oil prices rose to a record high today as global markets reacted to supply concerns...",
    )
else:
    uploaded = st.file_uploader("Upload a text file (.txt)", type=["txt"])
    if uploaded is not None:
        try:
            article_text = uploaded.read().decode("utf-8")
            st.text_area("Uploaded article preview:", article_text, height=140, disabled=True)
        except UnicodeDecodeError:
            st.error("Please upload a valid UTF-8 `.txt` file.")

# Predict button
if st.button("Classify Article", type="primary"):
    if not article_text or not clean_text(article_text):
        st.warning("Please enter or upload a non-empty news article with words.")
    else:
        X = prepare_sequence(
            article_text,
            word_index,
            config["vocab_size"],
            config["max_length"],
        )
        probs = model(X, training=False).numpy()[0]

        class_names = [config["label_map"][str(i)] for i in range(4)]
        best_idx = int(np.argmax(probs))
        best_label = class_names[best_idx]
        confidence = float(probs[best_idx])

        st.success(f"**Predicted Category:** {best_label} ({confidence:.1%} confidence)")

        prob_df = pd.DataFrame({
            "Category": class_names,
            "Probability": probs,
        }).set_index("Category")

        st.subheader("Class Probabilities")
        st.dataframe(prob_df.style.format({"Probability": "{:.2%}"}), width="stretch")

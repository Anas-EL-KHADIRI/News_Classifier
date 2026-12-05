# AG News Article Classifier (NLP & Deep Learning)

Automatic classification of news articles into **4 categories** (**World**, **Sports**, **Business**, **Sci/Tech**) using the [AG News](https://huggingface.co/datasets/SetFit/ag_news) dataset (`120,000` train / `7,600` test articles).

This project compares **Keras Embedding** vs. **Word2Vec (CBOW & Skip-Gram, frozen vs. fine-tuned)** with **SimpleRNN** and **LSTM** architectures, and deploys the best model in a **Streamlit** web application.

---

## Project Structure

```text
News_Classifier/
├── app/
│   └── app.py                      # Streamlit web application
├── data/
│   ├── raw/                        # Raw train.jsonl & test.jsonl
│   └── processed/                  # Shared splits, sequences.npz, tokenizer.json, config.json
├── docker/
│   └── Dockerfile.streamlit        # Docker image for Streamlit
├── docker-compose.yml              # Docker Compose config
├── models/
│   ├── keras_lstm/                 # Saved Keras Embedding + LSTM model
│   ├── word2vec/                   # Saved Gensim CBOW & Skip-Gram models
│   └── word2vec_rnn/               # Saved Word2Vec + SimpleRNN models
├── notebooks/
│   ├── EDA_NOTEBOOK.ipynb          # Partie 1: Data loading & EDA
│   ├── PREPROCESSING.ipynb         # Partie 2: Cleaning, stratified split, Keras Tokenizer & padding
│   ├── KERAS_LSTM.ipynb            # Partie 3: Keras Embedding + LSTM
│   ├── KERAS_SimpleRNN.ipynb       # Partie 3: Keras Embedding + SimpleRNN
│   ├── WORD2VEC_RNN.ipynb          # Partie 4: Word2Vec (CBOW/Skip-Gram) + SimpleRNN (frozen/fine-tuned)
│   ├── WORD2VEC_LSTM.ipynb         # Partie 4: Word2Vec (CBOW/Skip-Gram) + LSTM
│   └── COMPARISON.ipynb            # Partie 5: Full model comparison & analysis
├── results/
│   ├── keras_lstm/                 # Learning curves, confusion matrix & test metrics
│   ├── word2vec_rnn/               # Learning curves, confusion matrices & test metrics
│   └── comparison/                 # Summary table & comparison chart
├── src/
│   └── preprocessing/
│       └── clean.py                # Shared text cleaning & sequence padding for inference
└── requirements.txt
```

---

## Pipeline Summary

1. **EDA (`EDA_NOTEBOOK.ipynb`):** 120,000 train + 7,600 test articles, 0 missing values, 4 perfectly balanced classes (25% each), 99th percentile article length = **70 words** → `max_length = 70`.
2. **Preprocessing (`PREPROCESSING.ipynb`):** Lowercase, HTML entity removal, regex cleaning, whitespace normalization, stratified split (**85% Train / 15% Validation / untouched Test**), Keras `Tokenizer(num_words=20000, oov_token="<OOV>")` fitted on **train only** (no data leakage), post-padding to length 70.
3. **Modeling & Evaluation:** Same splits, same `vocab_size = 20,000`, `embedding_dim = 128`, `max_length = 70`, evaluated on the **exact same 7,600-article test set**.

---

## Test Set Results (7,600 Articles)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-score |
|---|---:|---:|---:|---:|
| **Keras Embedding + LSTM** *(Deployed)* | **91.74%** | **0.9176** | **0.9174** | **0.9173** |
| Word2Vec Skip-Gram + SimpleRNN (fine-tuned) | 90.46% | 0.9053 | 0.9046 | 0.9046 |
| Word2Vec CBOW + SimpleRNN (fine-tuned) | 89.54% | 0.8958 | 0.8954 | 0.8953 |
| Keras Embedding + SimpleRNN | 89.42% | 0.9000 | 0.8942 | 0.8942 |
| Word2Vec Skip-Gram + SimpleRNN (frozen) | 88.86% | 0.8902 | 0.8886 | 0.8885 |
| Word2Vec CBOW + SimpleRNN (frozen) | 87.68% | 0.8768 | 0.8768 | 0.8765 |

### Key Takeaways
- **LSTM vs. SimpleRNN:** LSTM beats SimpleRNN by preserving context across longer sequences.
- **Fine-Tuning Impact:** Setting `trainable=True` on Word2Vec embeddings improves SimpleRNN test accuracy by **+1.6% to +1.9%** on both Skip-Gram and CBOW.
- **Skip-Gram vs. CBOW:** Skip-Gram outperforms CBOW in both frozen and fine-tuned setups.
- **Selected Model:** **Keras Embedding + LSTM** (`91.74%` test accuracy, `0.9173` F1-score).

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App locally
```bash
streamlit run app/app.py
```

### 3. Or run with Docker
```bash
docker compose up --build
```
Then open `http://localhost:8502`.

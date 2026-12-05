# NewsClassify AI

An NLP-based multiclass news classification system using Word2Vec, Keras Embeddings, SimpleRNN, LSTM and Streamlit.

## Project Objective

Automatically classify English news articles into four categories:

- World
- Sports
- Business
- Science and Technology

## Dataset

AG News — 120,000 original training articles and 7,600 test articles.

The original training dataset is divided into 96,000 training samples and 24,000 validation samples.

## Technologies

- Python
- TensorFlow / Keras
- Gensim Word2Vec
- NLTK
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Docker

## Experimental Results

| Model | Test Accuracy |
|---|---:|
| Keras + SimpleRNN | 90.11% |
| Keras + BiLSTM | 91.55% |
| CBOW + SimpleRNN — Frozen | 86.45% |
| CBOW + SimpleRNN — Trainable | 87.45% |
| Skip-Gram + LSTM — Frozen | 92.46% |
| Skip-Gram + LSTM — Trainable | 92.33% |

The frozen Skip-Gram LSTM was selected as the deployment candidate based on the available validation results.

Different hyperparameters were used across experiments, so the results compare complete model configurations.

## Installation

Clone the repository:

```bash
git clone https://github.com/yassinmaftah/news-classifier-nlp.git
cd news-classifier-nlp
```

Start the development environment:

```bash
docker compose up -d --build jupyter
```

Retrieve the Jupyter URL:

```bash
docker compose exec jupyter jupyter server list
```

Execute `notebooks/02_preprocessing.ipynb` to generate the preprocessing artifacts.

Train the deployment model:

```bash
docker compose exec jupyter python -m src.train
```

Start the Streamlit application:

```bash
docker compose up -d streamlit
```

Open http://localhost:8501 in your browser.

## Project Structure

- `notebooks/` — EDA, preprocessing, experiments and model comparison.
- `src/` — Reusable preprocessing, training and prediction modules.
- `reports/` — Experimental results and learning curves.
- `models/` — Locally generated trained models.
- `artifacts/` — Generated tokenizer and configuration.
- `app.py` — Streamlit application.

Generated datasets, artifacts and trained models are excluded from Git and can be reproduced locally.

## Contributors

Yassine Maftah and Lahcen Ait Maskour.

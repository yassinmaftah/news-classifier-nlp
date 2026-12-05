import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from gensim.models import Word2Vec

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import tokenizer_from_json


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)



data = np.load(DATA_DIR / "sequences.npz")

X_train = data["X_train"]
X_val = data["X_val"]
y_train = data["y_train"]
y_val = data["y_val"]

train_df = pd.read_csv(DATA_DIR / "train.csv")



with open(ARTIFACTS_DIR / "tokenizer.json") as f:
    tokenizer = tokenizer_from_json(f.read())

with open(ARTIFACTS_DIR / "config.json") as f:
    config = json.load(f)

VOCAB_SIZE = config["vocab_size"]
MAX_LENGTH = config["max_length"]
NUM_CLASSES = config["num_classes"]

VECTOR_SIZE = 128



corpus = [
    text.split()
    for text in train_df["text"].fillna("").astype(str)
]



print("Training Word2Vec...")

w2v_model = Word2Vec(
    sentences=corpus,
    vector_size=VECTOR_SIZE,
    window=5,
    min_count=2,
    epochs=10,
    sg=1,
    workers=1,
    seed=42
)


rng = np.random.default_rng(42)

embedding_matrix = rng.uniform(
    -0.05,
    0.05,
    size=(VOCAB_SIZE, VECTOR_SIZE)
).astype(np.float32)

embedding_matrix[0] = 0

for word, idx in tokenizer.word_index.items():

    if idx >= VOCAB_SIZE:
        continue

    if word in w2v_model.wv:
        embedding_matrix[idx] = w2v_model.wv[word]



tf.keras.utils.set_random_seed(42)

model = Sequential([

    Input(shape=(MAX_LENGTH,), dtype="int32"),

    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=VECTOR_SIZE,
        weights=[embedding_matrix],
        mask_zero=True,
        trainable=False
    ),

    LSTM(64),

    Dropout(0.2),

    Dense(NUM_CLASSES, activation="softmax")
])



model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)



model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=128,
    callbacks=[
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]
)



model.save(MODELS_DIR / "news_classifier.keras")

print("Model saved successfully!")

import json
import numpy as np

from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json

from src.preprocessing import prepare_text


ROOT = Path(__file__).resolve().parent.parent


def load_artifacts():

    model = load_model(
        ROOT / "models" / "news_classifier.keras",
        compile=False
    )

    with open(ROOT / "artifacts" / "tokenizer.json") as f:
        tokenizer = tokenizer_from_json(f.read())

    with open(ROOT / "artifacts" / "config.json") as f:
        config = json.load(f)

    return model, tokenizer, config


def predict_news(text, model, tokenizer, config):

    sequence = prepare_text(
        text,
        tokenizer,
        config["max_length"]
    )

    probabilities = model.predict(
        sequence,
        verbose=0
    )[0]

    predicted_id = np.argmax(probabilities)

    category = config["class_names"][predicted_id]

    confidence = float(probabilities[predicted_id])

    return category, confidence, probabilities

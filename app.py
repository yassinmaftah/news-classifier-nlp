import streamlit as st
import pandas as pd

from src.predict import load_artifacts, predict_news


st.set_page_config(
    page_title="NewsClassify AI",
    page_icon="📰",
    layout="centered"
)


@st.cache_resource
def load_resources():

    return load_artifacts()


st.title("NewsClassify AI")

st.write(
    "Automatic news classification using NLP "
    "and Deep Learning."
)

try:
    model, tokenizer, config = load_resources()

except FileNotFoundError:
    st.error("Model or preprocessing files are missing.")
    st.code("python -m src.train")
    st.stop()


article = st.text_area(
    "Enter a news article",
    height=200,
    placeholder="Paste an English news article here..."
)


if st.button("Classify Article", type="primary"):

    if not article.strip():

        st.warning("Please enter a news article.")

    else:

        category, confidence, probabilities = predict_news(
            article,
            model,
            tokenizer,
            config
        )

        st.success(f"Predicted category: {category}")

        st.metric(
            "Model confidence",
            f"{confidence * 100:.2f}%"
        )

        results = pd.DataFrame({
            "Category": config["class_names"],
            "Probability": probabilities
        })

        st.subheader("Classification Probabilities")

        st.bar_chart(
            results.set_index("Category")
        )


st.divider()

st.caption(
    "Model: Word2Vec Skip-Gram + Frozen LSTM"
)

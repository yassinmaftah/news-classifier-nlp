import streamlit as st

st.set_page_config(
    page_title="NewsClassify AI",
    page_icon="📰",
    layout="centered",
)

st.title("NewsClassify AI")

st.write(
    "Automatic news classification using NLP "
    "and Deep Learning."
)

st.info("Development environment is ready.")

article = st.text_area(
    "Enter a news article",
    height=200,
)

if st.button("Classify"):
    if not article.strip():
        st.warning("Please enter a news article.")
    else:
        st.info("The classification model is not yet trained.")

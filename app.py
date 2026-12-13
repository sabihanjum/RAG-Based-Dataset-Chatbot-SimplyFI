"""Streamlit interface for the college FAQ RAG chatbot."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st
from dotenv import load_dotenv
from groq import APIError

from src.chatbot import DatasetChatbot
from src.data_loader import load_faq_dataset
from src.llm import GroqAnswerGenerator
from src.retriever import FaissRetriever, OnnxSentenceEncoder

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "data" / "college_faq.csv"
EMBEDDING_MODEL = "Qdrant/all-MiniLM-L6-v2-onnx"
load_dotenv(ROOT / ".env")


@st.cache_resource(show_spinner="Preparing the dataset search index...")
def create_chatbot() -> DatasetChatbot:
    documents = load_faq_dataset(DATASET_PATH)
    answer_generator = GroqAnswerGenerator()
    encoder = OnnxSentenceEncoder(EMBEDDING_MODEL)
    retriever = FaissRetriever(documents, encoder, top_k=3, similarity_threshold=0.34)
    return DatasetChatbot(retriever, answer_generator)


st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓")
st.title("🎓 College FAQ Chatbot")
st.caption(
    "Ask about the college. Answers are generated only from the supplied FAQ dataset."
)

with st.sidebar:
    st.subheader("About this project")
    st.write("Retrieval: all-MiniLM-L6-v2 (ONNX) + FAISS")
    st.write("Answer generation: Groq-hosted open-weight LLM")
    st.write("Dataset: `data/college_faq.csv`")
    st.info("Questions not supported by the dataset receive a clear fallback.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved dataset sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**Source {source.document.source_id}** "
                        f"(cosine similarity: {source.score:.3f})"
                    )
                    st.write(source.document.text)

if question := st.chat_input("Ask a question about the college"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            chatbot = create_chatbot()
            with st.spinner("Searching the dataset and preparing an answer..."):
                answer, sources = chatbot.answer(question)
            st.markdown(answer)
            if sources:
                with st.expander("Retrieved dataset sources"):
                    for source in sources:
                        st.markdown(
                            f"**Source {source.document.source_id}** "
                            f"(cosine similarity: {source.score:.3f})"
                        )
                        st.write(source.document.text)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        except APIError as error:
            st.error(
                "Groq could not complete the request. Check the model, network, "
                f"and API configuration. Details: {error}"
            )

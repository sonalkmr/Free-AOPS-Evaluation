# app/app.py
import streamlit as st
from langchain.chains import ConversationalRetrievalChain

from embeddings import get_embeddings
from llm import get_llm
from utils import load_ppts, chunk_documents, create_vectorstore
from dna_assessment import run_dna_quality_assessment


PPT_FOLDER = "data/ppts"

st.set_page_config(page_title="Free AOPS Evaluation", layout="wide")

st.title("📄 PPT Document Chatbot (FREE / LOCAL MODE)")

tab1, tab2 = st.tabs(["PPT Chatbot", "DNA Quality Assessment"])

with tab1:
    # ⬇️ MOVE YOUR EXISTING PPT CHATBOT UI HERE (no logic changes)
    uploaded_files = st.file_uploader(
    "📂 Upload PPT files",
    type=["pptx"],
    accept_multiple_files=True
)



with tab2:
    st.subheader("🧬 DNA Quality Assessment (Phase-2)")

    dna_text = st.text_area(
        "Paste DNA / scientific content here",
        height=300
    )

    if st.button("Evaluate DNA Quality"):
        if not dna_text.strip():
            st.warning("Please paste some content to evaluate.")
        else:
            llm = get_llm()
            result = run_dna_quality_assessment(dna_text, llm)
            st.write(result)



# Session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chain" not in st.session_state:
    st.session_state.chain = None


with st.sidebar:
    st.header("Configuration")
    if st.button("Process PPT Files"):
        with st.spinner("Processing PPTs..."):
            docs = load_ppts(PPT_FOLDER)
            chunks = chunk_documents(docs)

            embeddings = get_embeddings()
            vectorstore = create_vectorstore(chunks, embeddings)

            llm = get_llm()
            st.session_state.chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=vectorstore.as_retriever()
            )

        st.success("PPTs processed successfully!")


# Chat UI
if st.session_state.chain:
    query = st.chat_input("Ask a question about the PPTs")

    if query:
        result = st.session_state.chain({
            "question": query,
            "chat_history": st.session_state.chat_history
        })

        st.session_state.chat_history.append(
            (query, result["answer"])
        )

        for q, a in st.session_state.chat_history:
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Assistant:** {a}")
else:
    st.info("👈 Upload PPTs and click 'Process PPT Files' to start.")

import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.schema import Document

load_dotenv()

CHROMA_DB_DIR = "data/chroma"

st.set_page_config(page_title="Free AOPS Evaluation", layout="wide")
st.title("📄 PPT Document Chatbot (FREE / LOCAL MODE)")

# -------- Embeddings (FREE) --------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------- Local LLM (Ollama) --------
llm = Ollama(
    model="llama3",
    temperature=0
)

# -------- Upload PPT / Text --------
uploaded_files = st.file_uploader(
    "Upload PPT or Text files",
    accept_multiple_files=True
)

def process_files(files):
    docs = []
    for f in files:
        text = f.read().decode("utf-8", errors="ignore")
        docs.append(Document(page_content=text))
    return docs

if uploaded_files:
    docs = process_files(uploaded_files)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

    retriever = vectordb.as_retriever()

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    st.success("Documents indexed successfully!")

    query = st.text_input("Ask a question from your documents")

    if query:
        result = qa(query)
        st.write("### Answer")
        st.write(result["result"])

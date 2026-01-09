# app/utils.py
import os
import shutil
from langchain.document_loaders import UnstructuredPowerPointLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma

CHROMA_DIR = "data/chroma"

def load_ppts(folder_path: str):
    docs = []
    for file in os.listdir(folder_path):
        if file.endswith(".pptx"):
            loader = UnstructuredPowerPointLoader(
                os.path.join(folder_path, file)
            )
            docs.extend(loader.load())
    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(docs)


def create_vectorstore(chunks, embeddings):
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

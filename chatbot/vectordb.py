# =====================================================
# vectordb.py — FAISS Vector Database (Phase 5)
# =====================================================
# This module manages the FAISS vector database.
#
# What is FAISS?
# --------------
# FAISS (Facebook AI Similarity Search) is a library
# for fast similarity search. It stores embeddings and
# lets us quickly find the most similar vectors.
#
# Think of it like a smart filing cabinet:
# - We store document chunks as numbered vectors
# - When a user asks a question, we convert it to a vector
# - FAISS finds the closest matching document chunks
#
# Why save to disk?
# -----------------
# Creating embeddings for all documents takes time.
# By saving the FAISS index to disk, we only need to
# build it once. On subsequent runs, we just load it.
# =====================================================

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from utils.helpers import setup_logger, get_vectorstore_path, ensure_directory_exists

logger = setup_logger("vectordb")

# Default folder name for the FAISS index inside vectorstore/
FAISS_INDEX_NAME = "faiss_index"


def create_vector_store(
    chunks: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    save_path: str = None,
) -> FAISS:
    """
    Create a FAISS vector store from document chunks.

    This function:
    1. Takes text chunks and an embedding model
    2. Converts each chunk's text into a vector
    3. Stores all vectors in a FAISS index
    4. Saves the index to disk for future use

    Args:
        chunks: List of Document chunks to embed and store
        embedding_model: HuggingFace embedding model
        save_path: Where to save the FAISS index (default: vectorstore/)

    Returns:
        FAISS vector store instance
    """
    if not chunks:
        logger.error("❌ No chunks provided to create vector store.")
        raise ValueError("Cannot create vector store from empty chunks.")

    # Default save path
    if save_path is None:
        save_path = get_vectorstore_path()

    logger.info(f"🔄 Creating FAISS vector store from {len(chunks)} chunks...")

    # FAISS.from_documents() does three things:
    # 1. Embeds each chunk's text using the embedding model
    # 2. Creates a FAISS index from those embeddings
    # 3. Returns a searchable vector store
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )

    # Save to disk so we don't rebuild next time
    save_vector_store(vector_store, save_path)

    logger.info(f"✅ Vector store created with {len(chunks)} entries")
    return vector_store


def save_vector_store(vector_store: FAISS, save_path: str = None) -> None:
    """
    Save the FAISS vector store to disk.

    Args:
        vector_store: FAISS vector store to save
        save_path: Directory to save in (default: vectorstore/)
    """
    if save_path is None:
        save_path = get_vectorstore_path()

    # Create the directory if it doesn't exist
    ensure_directory_exists(save_path)

    # save_local() writes two files:
    # - index.faiss (the vector index)
    # - index.pkl (metadata and document content)
    vector_store.save_local(save_path, index_name=FAISS_INDEX_NAME)
    logger.info(f"💾 Vector store saved to: {save_path}")


def load_vector_store(
    embedding_model: HuggingFaceEmbeddings,
    load_path: str = None,
) -> Optional[FAISS]:
    """
    Load an existing FAISS vector store from disk.

    Args:
        embedding_model: Same embedding model used to create the store
        load_path: Directory containing the saved FAISS index

    Returns:
        FAISS vector store if found, None if not found
    """
    if load_path is None:
        load_path = get_vectorstore_path()

    # Check if the FAISS index files exist
    index_file = os.path.join(load_path, f"{FAISS_INDEX_NAME}.faiss")
    if not os.path.exists(index_file):
        logger.info("📂 No existing vector store found.")
        return None

    try:
        logger.info(f"🔄 Loading vector store from: {load_path}")

        # Load the saved FAISS index
        # allow_dangerous_deserialization=True is required because
        # FAISS uses pickle to save/load, which LangChain flags
        # as potentially unsafe. Since we created the file ourselves,
        # it's safe to load.
        vector_store = FAISS.load_local(
            load_path,
            embedding_model,
            index_name=FAISS_INDEX_NAME,
            allow_dangerous_deserialization=True,
        )

        logger.info(f"✅ Vector store loaded successfully")
        return vector_store

    except Exception as e:
        logger.error(f"❌ Failed to load vector store: {e}")
        return None


def vector_store_exists(path: str = None) -> bool:
    """
    Check if a FAISS vector store already exists on disk.

    Args:
        path: Path to check (default: vectorstore/)

    Returns:
        True if the vector store files exist
    """
    if path is None:
        path = get_vectorstore_path()

    index_file = os.path.join(path, f"{FAISS_INDEX_NAME}.faiss")
    return os.path.exists(index_file)


# =====================================================
# Quick Test
# =====================================================
if __name__ == "__main__":
    from chatbot.loader import load_all_pdfs
    from chatbot.splitter import split_documents
    from chatbot.embeddings import get_embedding_model

    # Full pipeline test
    docs = load_all_pdfs()
    if docs:
        chunks = split_documents(docs)
        model = get_embedding_model()
        vs = create_vector_store(chunks, model)

        # Test search
        results = vs.similarity_search("test query", k=2)
        print(f"\n--- Search Results ---")
        for i, doc in enumerate(results):
            print(f"\nResult {i + 1}:")
            print(f"Content: {doc.page_content[:150]}...")
    else:
        print("No documents found. Add PDFs to documents/ folder.")

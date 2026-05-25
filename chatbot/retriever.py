# =====================================================
# retriever.py — Document Retrieval (Phase 6)
# =====================================================
# This module retrieves the most relevant document
# chunks for a given user query.
#
# How retrieval works:
# 1. User asks a question (e.g., "What is machine learning?")
# 2. The question is converted to an embedding vector
# 3. FAISS finds the closest matching document chunks
# 4. The top-k most similar chunks are returned
#
# These chunks are then passed to the LLM as "context"
# so it can answer based on the actual documents.
# =====================================================

from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever

from utils.helpers import setup_logger

logger = setup_logger("retriever")

# Number of most-similar chunks to retrieve
DEFAULT_TOP_K = 3


def get_retriever(
    vector_store: FAISS,
    top_k: int = DEFAULT_TOP_K,
) -> VectorStoreRetriever:
    """
    Create a retriever from the FAISS vector store.

    A retriever is a LangChain abstraction that wraps
    the vector store's search functionality. It's used
    in chains to automatically fetch relevant context.

    Args:
        vector_store: FAISS vector store with embedded documents
        top_k: Number of similar chunks to retrieve (default: 3)

    Returns:
        VectorStoreRetriever configured for similarity search
    """
    # .as_retriever() converts the vector store into a
    # retriever that can be used in LangChain chains.
    # search_kwargs controls how many results to return.
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )

    logger.info(f"✅ Retriever created (top_k={top_k})")
    return retriever


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list:
    """
    Directly retrieve relevant document chunks for a query.

    This is a helper function for testing and debugging.
    In production, the retriever is used inside a chain.

    Args:
        vector_store: FAISS vector store
        query: User's question
        top_k: Number of results to return

    Returns:
        List of the most relevant Document chunks
    """
    if not query.strip():
        logger.warning("⚠️ Empty query provided.")
        return []

    logger.info(f"🔍 Retrieving top {top_k} chunks for: '{query[:50]}...'")

    # similarity_search() converts the query to an embedding
    # and finds the most similar document chunks
    results = vector_store.similarity_search(query, k=top_k)

    # Log retrieved chunks for debugging
    for i, doc in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        logger.info(
            f"  📄 Chunk {i + 1}: {source} (page {page}) — "
            f"{len(doc.page_content)} chars"
        )

    return results


# =====================================================
# Quick Test
# =====================================================
if __name__ == "__main__":
    from chatbot.loader import load_all_pdfs
    from chatbot.splitter import split_documents
    from chatbot.embeddings import get_embedding_model
    from chatbot.vectordb import create_vector_store, load_vector_store, vector_store_exists

    # Load or create vector store
    embed_model = get_embedding_model()

    if vector_store_exists():
        vs = load_vector_store(embed_model)
    else:
        docs = load_all_pdfs()
        chunks = split_documents(docs)
        vs = create_vector_store(chunks, embed_model)

    if vs:
        # Test retrieval
        test_query = "What is this document about?"
        results = retrieve_relevant_chunks(vs, test_query)

        print(f"\n--- Retrieval Results for: '{test_query}' ---")
        for i, doc in enumerate(results):
            print(f"\nChunk {i + 1}:")
            print(f"Content: {doc.page_content[:200]}...")

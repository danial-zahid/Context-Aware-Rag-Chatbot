# =====================================================
# splitter.py — Text Chunking (Phase 3)
# =====================================================
# This module splits loaded PDF documents into smaller
# text chunks. Why? Because:
#
# 1. LLMs have a limited context window (token limit)
# 2. Smaller chunks = more precise retrieval
# 3. We can find the EXACT relevant section, not the
#    entire document
#
# We use RecursiveCharacterTextSplitter because it:
# - Tries to split on natural boundaries (paragraphs,
#   sentences, words) before resorting to characters
# - Preserves readable, meaningful text chunks
# =====================================================

from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from utils.helpers import setup_logger

logger = setup_logger("splitter")

# =====================================================
# Configuration Constants
# =====================================================
# chunk_size: Maximum number of characters per chunk.
#   - 500 chars is a good balance between context and
#     precision. Too large = less precise retrieval.
#     Too small = loses context.
#
# chunk_overlap: Number of overlapping characters between
#   consecutive chunks. This ensures that if a sentence
#   is split across two chunks, both chunks still contain
#   the full sentence for better retrieval.
# =====================================================
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter with the specified settings.

    The RecursiveCharacterTextSplitter tries to split text
    in this order of preference:
    1. Double newlines (paragraph breaks)
    2. Single newlines
    3. Spaces (word boundaries)
    4. Individual characters (last resort)

    Args:
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlapping characters between chunks

    Returns:
        Configured text splitter instance
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # These are the separators tried in order:
        separators=["\n\n", "\n", " ", ""],
        length_function=len,  # Use character count for length
    )
    return splitter


def split_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split a list of Documents into smaller chunks.

    Each input Document (a full PDF page) is split into
    multiple smaller Documents. The metadata (source file,
    page number) is preserved in each chunk.

    Args:
        documents: List of Document objects to split
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlapping characters between chunks

    Returns:
        List of chunked Document objects

    Example:
        A 2000-character page with chunk_size=500 becomes
        approximately 4 chunks (with some overlap).
    """
    if not documents:
        logger.warning("⚠️ No documents provided for splitting.")
        return []

    # Create the splitter
    splitter = create_text_splitter(chunk_size, chunk_overlap)

    # Split all documents into chunks
    # .split_documents() handles the splitting and preserves metadata
    chunks = splitter.split_documents(documents)

    logger.info(
        f"✅ Split {len(documents)} document(s) into {len(chunks)} chunk(s) "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )

    return chunks


# =====================================================
# Quick Test — Run this file directly to test splitting
# =====================================================
if __name__ == "__main__":
    from chatbot.loader import load_all_pdfs

    # Load documents first
    docs = load_all_pdfs()
    if docs:
        # Split into chunks
        chunks = split_documents(docs)

        # Show a sample chunk
        if chunks:
            print(f"\n--- Sample Chunk (first) ---")
            print(f"Content: {chunks[0].page_content[:200]}...")
            print(f"Metadata: {chunks[0].metadata}")
            print(f"Chunk length: {len(chunks[0].page_content)} chars")
    else:
        print("No documents to split. Add PDFs to documents/ folder.")

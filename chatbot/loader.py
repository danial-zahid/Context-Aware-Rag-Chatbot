# =====================================================
# loader.py — PDF Document Loading (Phase 2)
# =====================================================
# This module handles loading PDF documents from the
# documents/ folder. It uses LangChain's PyPDFLoader
# to read each PDF and convert pages into Document
# objects that LangChain can process.
#
# What is a Document object?
#   - It has 'page_content' (the text from the PDF)
#   - It has 'metadata' (source file, page number, etc.)
# =====================================================

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from utils.helpers import setup_logger, get_documents_path

# Create a logger for this module
logger = setup_logger("loader")


def load_single_pdf(file_path: str) -> List[Document]:
    """
    Load a single PDF file and return its pages as Documents.

    PyPDFLoader reads each page of the PDF separately.
    Each page becomes one Document object.

    Args:
        file_path: Full path to the PDF file

    Returns:
        List of Document objects (one per page)

    Raises:
        Exception: If the PDF cannot be read
    """
    try:
        # PyPDFLoader is a LangChain class that reads PDFs
        loader = PyPDFLoader(file_path)

        # .load() reads all pages and returns a list of Documents
        documents = loader.load()

        logger.info(f"✅ Loaded '{os.path.basename(file_path)}' — {len(documents)} page(s)")
        return documents

    except Exception as e:
        # If a PDF is corrupted or unreadable, log the error
        # but don't crash the entire application
        logger.error(f"❌ Failed to load '{os.path.basename(file_path)}': {e}")
        return []


def load_all_pdfs(directory: str = None) -> List[Document]:
    """
    Load ALL PDF files from the specified directory.

    This function:
    1. Scans the directory for .pdf files
    2. Loads each one using PyPDFLoader
    3. Combines all pages into a single list
    4. Skips any files that fail to load

    Args:
        directory: Path to folder containing PDFs.
                   Defaults to the project's documents/ folder.

    Returns:
        Combined list of all Document objects from all PDFs
    """
    # Use default documents/ path if none provided
    if directory is None:
        directory = get_documents_path()

    # Check if the directory exists
    if not os.path.exists(directory):
        logger.warning(f"⚠️ Documents directory not found: {directory}")
        return []

    # Find all PDF files in the directory
    # os.listdir() returns all filenames in the folder
    pdf_files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(".pdf")
    ]

    # Check if we found any PDFs
    if not pdf_files:
        logger.warning(f"⚠️ No PDF files found in: {directory}")
        return []

    logger.info(f"📂 Found {len(pdf_files)} PDF file(s) in '{directory}'")

    # Load each PDF and combine all documents
    all_documents = []
    for pdf_path in pdf_files:
        docs = load_single_pdf(pdf_path)
        all_documents.extend(docs)  # .extend() adds all items from docs

    logger.info(f"📄 Total pages loaded: {len(all_documents)}")
    return all_documents


# =====================================================
# Quick Test — Run this file directly to test loading
# =====================================================
# Usage: python -m chatbot.loader
# =====================================================
if __name__ == "__main__":
    docs = load_all_pdfs()
    if docs:
        # Show the first 200 characters of the first page
        print(f"\n--- Preview of first page ---")
        print(docs[0].page_content[:200])
        print(f"\n--- Metadata ---")
        print(docs[0].metadata)
    else:
        print("No documents loaded. Place PDF files in the documents/ folder.")

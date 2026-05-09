# =====================================================
# helpers.py — Utility Functions
# =====================================================
# This file contains helper functions used across
# the chatbot project. These are general-purpose
# utilities that don't belong to any specific module.
# =====================================================

import os
import logging

# =====================================================
# Setup Logging
# =====================================================
# Logging helps us track what the application is doing.
# Instead of using print(), logging gives us levels:
#   - DEBUG:   Detailed info for debugging
#   - INFO:    General operational messages
#   - WARNING: Something unexpected but not breaking
#   - ERROR:   Something went wrong
# =====================================================

def setup_logger(name: str = "rag-chatbot") -> logging.Logger:
    """
    Create and configure a logger for the application.

    Args:
        name: Name for the logger (default: 'rag-chatbot')

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Only add handler if logger doesn't already have one
    # (prevents duplicate log messages)
    if not logger.handlers:
        logger.setLevel(logging.INFO)

        # Create console handler — prints logs to terminal
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)

        # Format: timestamp - logger name - level - message
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def get_project_root() -> str:
    """
    Get the absolute path to the project root directory.

    This function goes up from utils/ to the project root.
    Useful for building paths to documents/ and vectorstore/.

    Returns:
        Absolute path to project root
    """
    # __file__ is the path to THIS file (helpers.py)
    # We go up two levels: utils/ -> project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    return project_root


def get_documents_path() -> str:
    """
    Get the path to the documents/ folder.

    Returns:
        Absolute path to documents directory
    """
    return os.path.join(get_project_root(), "documents")


def get_vectorstore_path() -> str:
    """
    Get the path to the vectorstore/ folder.

    Returns:
        Absolute path to vectorstore directory
    """
    return os.path.join(get_project_root(), "vectorstore")


def ensure_directory_exists(path: str) -> None:
    """
    Create a directory if it doesn't already exist.

    Args:
        path: Directory path to create
    """
    os.makedirs(path, exist_ok=True)


def count_pdf_files(directory: str) -> int:
    """
    Count the number of PDF files in a directory.

    Args:
        directory: Path to directory to scan

    Returns:
        Number of PDF files found
    """
    if not os.path.exists(directory):
        return 0

    count = 0
    for filename in os.listdir(directory):
        if filename.lower().endswith(".pdf"):
            count += 1
    return count


def format_file_size(size_bytes: int) -> str:
    """
    Convert bytes to a human-readable file size string.

    Args:
        size_bytes: File size in bytes

    Returns:
        Human-readable string like '2.5 MB'
    """
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"

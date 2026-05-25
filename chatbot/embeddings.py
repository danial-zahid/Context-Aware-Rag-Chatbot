# =====================================================
# embeddings.py — Text Embeddings (Phase 4)
# =====================================================
# This module creates text embeddings using HuggingFace's
# sentence-transformers model.
#
# What are embeddings?
# --------------------
# Embeddings convert text into numerical vectors (lists
# of numbers). Similar texts produce similar vectors.
#
# Example (simplified):
#   "I love dogs"  → [0.2, 0.8, 0.1, ...]
#   "I like puppies" → [0.2, 0.7, 0.1, ...]  ← similar!
#   "The weather is sunny" → [0.9, 0.1, 0.5, ...]  ← different
#
# Why do we need them?
# --------------------
# Computers can't understand text directly. By converting
# text to numbers, we can mathematically compare how
# similar two pieces of text are. This is how the chatbot
# finds relevant document sections for your question.
#
# Model: all-MiniLM-L6-v2
# - Small and fast (good for local use)
# - Produces 384-dimensional vectors
# - Great quality for its size
# =====================================================

from langchain_huggingface import HuggingFaceEmbeddings

from utils.helpers import setup_logger

logger = setup_logger("embeddings")

# The model name from HuggingFace
# This model is downloaded automatically on first use (~80MB)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
) -> HuggingFaceEmbeddings:
    """
    Create and return a HuggingFace embedding model.

    On first run, the model is downloaded from HuggingFace
    and cached locally. Subsequent runs load from cache.

    Args:
        model_name: HuggingFace model identifier

    Returns:
        HuggingFaceEmbeddings instance ready to create embeddings

    Raises:
        Exception: If model download or loading fails
    """
    try:
        logger.info(f"🔄 Loading embedding model: {model_name}")

        # Create the embedding model
        # model_kwargs: passed to the underlying model
        #   - device='cpu': use CPU (no GPU needed)
        # encode_kwargs: passed when encoding text
        #   - normalize_embeddings=True: makes similarity
        #     comparison more reliable
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info(f"✅ Embedding model loaded successfully")
        return embeddings

    except Exception as e:
        logger.error(f"❌ Failed to load embedding model: {e}")
        raise


# =====================================================
# Quick Test — Run this file to verify embeddings work
# =====================================================
if __name__ == "__main__":
    # Create the model
    model = get_embedding_model()

    # Test with sample text
    test_text = "This is a test sentence for embeddings."
    vector = model.embed_query(test_text)

    print(f"\n--- Embedding Test ---")
    print(f"Input text: '{test_text}'")
    print(f"Vector dimensions: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")
    print(f"✅ Embeddings are working!")

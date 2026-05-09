# =====================================================
# memory.py — Conversation Memory (Phase 8)
# =====================================================
# This module manages conversation history so the
# chatbot can handle follow-up questions.
#
# Why is memory important?
# ------------------------
# Without memory, every question is treated independently.
#
# Example WITHOUT memory:
#   User: "What is Python?"
#   Bot: "Python is a programming language..."
#   User: "Who created it?"
#   Bot: "I don't know what 'it' refers to."  ← BAD!
#
# Example WITH memory:
#   User: "What is Python?"
#   Bot: "Python is a programming language..."
#   User: "Who created it?"
#   Bot: "Python was created by Guido van Rossum."  ← GOOD!
#
# How it works with Streamlit:
# ----------------------------
# Streamlit reruns the entire script on every interaction.
# We use st.session_state to persist the chat history
# across reruns. This module provides helper functions
# to manage that history.
# =====================================================

from typing import List, Tuple

from langchain_core.messages import HumanMessage, AIMessage

from utils.helpers import setup_logger

logger = setup_logger("memory")


def initialize_chat_history() -> List:
    """
    Create an empty chat history list.

    The chat history stores messages as LangChain message
    objects (HumanMessage and AIMessage). These are used
    by the RAG chain to understand conversation context.

    Returns:
        Empty list to store chat messages
    """
    logger.info("🧠 Chat history initialized")
    return []


def add_message_to_history(
    chat_history: List,
    human_message: str,
    ai_message: str,
) -> List:
    """
    Add a human-AI message pair to the chat history.

    Each exchange is stored as two LangChain message objects:
    - HumanMessage: What the user said
    - AIMessage: What the bot responded

    Args:
        chat_history: Existing chat history list
        human_message: The user's question
        ai_message: The bot's response

    Returns:
        Updated chat history
    """
    chat_history.append(HumanMessage(content=human_message))
    chat_history.append(AIMessage(content=ai_message))

    logger.info(
        f"💬 History updated — "
        f"Total exchanges: {len(chat_history) // 2}"
    )
    return chat_history


def get_chat_history(chat_history: List) -> List:
    """
    Get the chat history in LangChain message format.

    This is used by the RAG chain's MessagesPlaceholder
    to inject previous messages into the prompt.

    Args:
        chat_history: List of HumanMessage/AIMessage objects

    Returns:
        The chat history list (same reference)
    """
    return chat_history


def clear_chat_history() -> List:
    """
    Clear the chat history and start fresh.

    Returns:
        Empty chat history list
    """
    logger.info("🗑️ Chat history cleared")
    return initialize_chat_history()


def get_display_history(chat_history: List) -> List[Tuple[str, str]]:
    """
    Convert LangChain messages to simple tuples for display.

    Streamlit needs simple (role, content) tuples for
    rendering chat messages. This converts from LangChain's
    HumanMessage/AIMessage format.

    Args:
        chat_history: List of LangChain message objects

    Returns:
        List of (role, content) tuples
        Example: [("human", "Hi"), ("ai", "Hello!")]
    """
    display_messages = []
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            display_messages.append(("human", msg.content))
        elif isinstance(msg, AIMessage):
            display_messages.append(("ai", msg.content))
    return display_messages


# =====================================================
# Quick Test
# =====================================================
if __name__ == "__main__":
    # Create history
    history = initialize_chat_history()

    # Add some messages
    history = add_message_to_history(history, "What is Python?", "Python is a programming language.")
    history = add_message_to_history(history, "Who created it?", "Guido van Rossum created Python.")

    # Display
    display = get_display_history(history)
    print("\n--- Chat History ---")
    for role, content in display:
        prefix = "👤 User" if role == "human" else "🤖 Bot"
        print(f"{prefix}: {content}")

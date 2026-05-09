# =====================================================
# prompt.py — Prompt Templates (Phase 7)
# =====================================================
# This module defines the prompt template used by the
# LLM to generate answers.
#
# What is a Prompt Template?
# --------------------------
# A prompt template is a pre-formatted instruction that
# tells the LLM exactly HOW to answer. It includes:
#   - System instructions (rules for the AI)
#   - Context (relevant document chunks)
#   - Chat history (previous conversation)
#   - The user's current question
#
# Why is this important?
# ----------------------
# Without a good prompt, the LLM might:
#   - Make up information (hallucinate)
#   - Ignore the documents
#   - Give irrelevant answers
#
# Our prompt specifically tells the LLM to ONLY use
# the provided context and to say "I don't know" if
# the answer isn't in the documents.
# =====================================================

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from utils.helpers import setup_logger

logger = setup_logger("prompt")


def get_rag_prompt() -> ChatPromptTemplate:
    """
    Create the RAG prompt template.

    This template has four parts:
    1. System message — tells the LLM its role and rules
    2. Chat history — previous messages for context
    3. Context — relevant document chunks from FAISS
    4. User question — the current question

    The {context} and {input} variables are filled in
    automatically by the RAG chain at runtime.

    Returns:
        ChatPromptTemplate configured for RAG
    """
    # Define the system prompt with strict rules
    system_prompt = """You are a helpful and knowledgeable assistant that answers questions based on the provided document context.

RULES:
1. Answer ONLY based on the provided context below.
2. If the answer is not found in the context, say: "I could not find that information in the documents."
3. Do NOT make up or assume any information.
4. Be concise but thorough in your answers.
5. If the context contains partial information, share what you found and mention that the information may be incomplete.
6. When possible, reference which part of the document your answer comes from.

CONTEXT FROM DOCUMENTS:
{context}"""

    # Build the prompt template
    # ChatPromptTemplate creates a structured conversation prompt
    prompt = ChatPromptTemplate.from_messages([
        # System message — sets the AI's behavior
        ("system", system_prompt),

        # MessagesPlaceholder — inserts the chat history here
        # This allows the LLM to see previous messages for
        # context-aware follow-up responses
        MessagesPlaceholder(variable_name="chat_history"),

        # User's current question
        ("human", "{input}"),
    ])

    logger.info("✅ RAG prompt template created")
    return prompt


def get_standalone_question_prompt() -> ChatPromptTemplate:
    """
    Create a prompt that rewrites follow-up questions
    into standalone questions.

    Why is this needed?
    -------------------
    When a user asks a follow-up question like "Tell me
    more about that", the retriever doesn't know what
    "that" refers to. This prompt reformulates the
    question using chat history so the retriever can
    find relevant documents.

    Example:
        Chat history: "What is Python?" → "Python is a programming language."
        Follow-up: "Who created it?"
        Reformulated: "Who created Python?"

    Returns:
        ChatPromptTemplate for question reformulation
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Given the following conversation and a follow-up question, "
         "rephrase the follow-up question to be a standalone question "
         "that can be understood without the conversation history. "
         "If the question is already standalone, return it as is."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    logger.info("✅ Standalone question prompt created")
    return prompt


# =====================================================
# Quick Test
# =====================================================
if __name__ == "__main__":
    rag_prompt = get_rag_prompt()
    print("--- RAG Prompt Template ---")
    print(rag_prompt.pretty_repr())

    print("\n--- Standalone Question Prompt ---")
    standalone_prompt = get_standalone_question_prompt()
    print(standalone_prompt.pretty_repr())

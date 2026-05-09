# =====================================================
# chain.py — Complete RAG Chain (Phase 9)
# =====================================================
# This module wires everything together into a single
# RAG (Retrieval-Augmented Generation) chain.
#
# Full Flow:
# ----------
#   User Query
#     → Rephrase as standalone question (if follow-up)
#     → Retrieve relevant chunks from FAISS
#     → Build prompt: [system rules + context + history + query]
#     → Send to Ollama LLM
#     → Return final response
#
# LangChain Chain Types Used:
# ---------------------------
# - create_history_aware_retriever:
#     Rewrites follow-up questions using chat history
#     before sending to the retriever.
#
# - create_stuff_documents_chain:
#     "Stuffs" (injects) retrieved document chunks into
#     the prompt template as {context}.
#
# - create_retrieval_chain:
#     Combines the retriever + document chain into one
#     end-to-end pipeline.
# =====================================================

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama

from chatbot.prompt import get_rag_prompt, get_standalone_question_prompt
from utils.helpers import setup_logger

logger = setup_logger("chain")


def build_rag_chain(
    retriever: VectorStoreRetriever,
    llm: ChatOllama,
):
    """
    Build the complete RAG chain.

    This chain does the following automatically:
    1. Takes user input and chat history
    2. Rewrites follow-up questions to be standalone
    3. Retrieves relevant document chunks
    4. Injects chunks + history into the prompt
    5. Sends to LLM and returns the answer

    Args:
        retriever: FAISS retriever (from retriever.py)
        llm: Ollama LLM instance (from llm.py)

    Returns:
        Complete RAG chain ready to invoke
    """
    logger.info("🔄 Building RAG chain...")

    # -----------------------------------------------
    # Step 1: History-Aware Retriever
    # -----------------------------------------------
    # Problem: If user says "Tell me more about that",
    # the retriever doesn't know what "that" means.
    #
    # Solution: This chain rewrites the question using
    # chat history before retrieving documents.
    #
    # Example:
    #   History: "What is LangChain?"
    #   Follow-up: "Who made it?"
    #   Rewritten: "Who made LangChain?"
    # -----------------------------------------------
    standalone_prompt = get_standalone_question_prompt()
    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=retriever,
        prompt=standalone_prompt,
    )

    # -----------------------------------------------
    # Step 2: Document Chain (Context Injection)
    # -----------------------------------------------
    # "Stuffing" means taking all retrieved documents
    # and inserting them into the prompt as {context}.
    # The LLM then reads this context to answer.
    # -----------------------------------------------
    rag_prompt = get_rag_prompt()
    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=rag_prompt,
    )

    # -----------------------------------------------
    # Step 3: Full Retrieval Chain
    # -----------------------------------------------
    # Combines the history-aware retriever with the
    # document chain into one complete pipeline.
    #
    # Input:  {"input": "user question", "chat_history": [...]}
    # Output: {"answer": "...", "context": [...docs...]}
    # -----------------------------------------------
    rag_chain = create_retrieval_chain(
        retriever=history_aware_retriever,
        combine_docs_chain=document_chain,
    )

    logger.info("✅ RAG chain built successfully")
    return rag_chain


def ask_question(
    chain,
    question: str,
    chat_history: list,
) -> str:
    """
    Ask a question using the RAG chain.

    This is the main function called from the Streamlit UI.
    It handles invoking the chain and extracting the answer.

    Args:
        chain: The built RAG chain
        question: User's question
        chat_history: List of previous HumanMessage/AIMessage

    Returns:
        The LLM's answer as a string

    Raises:
        Exception: If the chain fails to process the question
    """
    if not question.strip():
        return "Please enter a question."

    logger.info(f"❓ Processing question: '{question[:60]}...'")

    # Invoke the chain with the question and history
    # The chain returns a dict with 'answer' and 'context'
    response = chain.invoke({
        "input": question,
        "chat_history": chat_history,
    })

    # Extract just the answer text
    answer = response.get("answer", "I could not generate a response.")

    logger.info("✅ Response generated")
    return answer

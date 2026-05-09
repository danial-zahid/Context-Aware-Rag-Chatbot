# =====================================================
# app.py — Streamlit UI (Phase 10)
# =====================================================
# This is the main entry point for the chatbot.
# Run with: streamlit run app.py
#
# Streamlit works differently from normal Python:
# - The ENTIRE script reruns on every user interaction
# - st.session_state persists data across reruns
# - This is why we store chat history in session_state
# =====================================================

import os
import shutil
import streamlit as st

# Import all chatbot modules
from chatbot.loader import load_all_pdfs
from chatbot.splitter import split_documents
from chatbot.embeddings import get_embedding_model
from chatbot.vectordb import (
    create_vector_store,
    load_vector_store,
    vector_store_exists,
)
from chatbot.retriever import get_retriever
from chatbot.llm import get_llm, get_available_model_name
from chatbot.chain import build_rag_chain, ask_question
from chatbot.memory import (
    initialize_chat_history,
    add_message_to_history,
    clear_chat_history,
    get_display_history,
)
from utils.helpers import setup_logger, count_pdf_files, get_documents_path

logger = setup_logger("app")

# =====================================================
# Page Configuration
# =====================================================
st.set_page_config(
    page_title="RAG Chatbot — Ask Your Documents",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# Custom CSS — Premium Dark Theme
# =====================================================
st.markdown("""
<style>
    /* ---- Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ---- Global ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---- Background ---- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* ---- Main container ---- */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }

    /* ---- App Title ---- */
    .app-title {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .app-subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }

    /* ---- Chat message containers ---- */
    .user-bubble {
        background: linear-gradient(135deg, #6d28d9, #4f46e5);
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 12px 18px;
        margin: 8px 0;
        margin-left: 15%;
        box-shadow: 0 4px 15px rgba(109, 40, 217, 0.3);
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .bot-bubble {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        color: #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 12px 18px;
        margin: 8px 0;
        margin-right: 15%;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .user-label {
        font-size: 0.75rem;
        color: #a78bfa;
        font-weight: 600;
        margin-bottom: 4px;
        text-align: right;
    }

    .bot-label {
        font-size: 0.75rem;
        color: #60a5fa;
        font-weight: 600;
        margin-bottom: 4px;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.9);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    [data-testid="stSidebar"] .stMarkdown {
        color: #94a3b8;
    }

    /* ---- Status badges ---- */
    .status-ok {
        background: rgba(52, 211, 153, 0.15);
        border: 1px solid #34d399;
        color: #34d399;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.82rem;
        font-weight: 500;
        text-align: center;
        margin: 4px 0;
    }

    .status-warn {
        background: rgba(251, 191, 36, 0.15);
        border: 1px solid #fbbf24;
        color: #fbbf24;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.82rem;
        font-weight: 500;
        text-align: center;
        margin: 4px 0;
    }

    .status-error {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid #ef4444;
        color: #ef4444;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.82rem;
        font-weight: 500;
        text-align: center;
        margin: 4px 0;
    }

    /* ---- Input box ---- */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(167, 139, 250, 0.4);
        border-radius: 12px;
        color: white;
        font-family: 'Inter', sans-serif;
    }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(135deg, #6d28d9, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #7c3aed, #6366f1);
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(109, 40, 217, 0.4);
    }

    /* ---- Divider ---- */
    hr {
        border: none;
        border-top: 1px solid rgba(255,255,255,0.08);
        margin: 1.5rem 0;
    }

    /* ---- Spinner text ---- */
    .stSpinner > div {
        color: #a78bfa !important;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# Session State Initialization
# =====================================================
# Streamlit reruns the script on every interaction.
# session_state persists these variables across reruns.
# =====================================================

def init_session_state():
    """Initialize all session state variables on first run."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = initialize_chat_history()

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None

    if "pdf_count" not in st.session_state:
        st.session_state.pdf_count = 0

    if "active_model" not in st.session_state:
        st.session_state.active_model = "Not connected"

    if "db_status" not in st.session_state:
        st.session_state.db_status = "Not loaded"

    if "system_ready" not in st.session_state:
        st.session_state.system_ready = False

    if "error_message" not in st.session_state:
        st.session_state.error_message = None


# =====================================================
# System Initialization
# =====================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model_cached():
    """
    Load the embedding model (cached — only loads once).
    The @st.cache_resource decorator ensures this expensive
    operation only runs once per session, not on every rerun.
    """
    return get_embedding_model()


def initialize_system():
    """
    Full system initialization:
    1. Load embedding model
    2. Load or create vector store
    3. Connect to Ollama LLM
    4. Build RAG chain

    Called when user clicks 'Initialize System'.
    """
    st.session_state.error_message = None

    # ---- Step 1: Embedding Model ----
    with st.spinner("🔄 Loading embedding model..."):
        try:
            embed_model = load_embedding_model_cached()
            st.session_state.embedding_model = embed_model
        except Exception as e:
            st.session_state.error_message = f"❌ Failed to load embeddings: {e}"
            return

    # ---- Step 2: Count PDFs ----
    pdf_count = count_pdf_files(get_documents_path())
    st.session_state.pdf_count = pdf_count

    if pdf_count == 0:
        st.session_state.error_message = (
            "⚠️ No PDF files found in the `documents/` folder.\n\n"
            "Please add at least one PDF and restart."
        )
        return

    # ---- Step 3: Vector Store ----
    with st.spinner("🔄 Loading vector database..."):
        try:
            if vector_store_exists():
                # Load existing vector store (fast)
                vs = load_vector_store(embed_model)
                st.session_state.db_status = "Loaded from disk ✅"
            else:
                # Build from scratch (slower, only first time)
                with st.spinner("📚 Building vector database from PDFs..."):
                    docs = load_all_pdfs()
                    if not docs:
                        st.session_state.error_message = "❌ Could not load any PDF documents."
                        return
                    chunks = split_documents(docs)
                    vs = create_vector_store(chunks, embed_model)
                    st.session_state.db_status = f"Built from {len(chunks)} chunks ✅"

            st.session_state.vector_store = vs

        except Exception as e:
            st.session_state.error_message = f"❌ Vector database error: {e}"
            st.session_state.db_status = "Error ❌"
            return

    # ---- Step 4: LLM ----
    with st.spinner("🔄 Connecting to Ollama..."):
        try:
            llm = get_llm()
            active_model = get_available_model_name()
            st.session_state.active_model = active_model
        except ConnectionError as e:
            st.session_state.error_message = str(e)
            st.session_state.active_model = "Not connected ❌"
            return

    # ---- Step 5: RAG Chain ----
    with st.spinner("🔄 Building RAG chain..."):
        try:
            retriever = get_retriever(vs)
            chain = build_rag_chain(retriever, llm)
            st.session_state.rag_chain = chain
            st.session_state.system_ready = True
        except Exception as e:
            st.session_state.error_message = f"❌ Failed to build RAG chain: {e}"
            return


# =====================================================
# Sidebar
# =====================================================

def render_sidebar():
    """Render the sidebar with system status and controls."""
    with st.sidebar:
        st.markdown("## 🤖 RAG Chatbot")
        st.markdown("*Powered by LangChain + Ollama*")
        st.markdown("---")

        # System Status
        st.markdown("### 📊 System Status")

        # PDF Count
        pdf_count = st.session_state.pdf_count
        if pdf_count > 0:
            st.markdown(
                f'<div class="status-ok">📄 {pdf_count} PDF(s) loaded</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-warn">📄 No PDFs found</div>',
                unsafe_allow_html=True,
            )

        # Vector DB Status
        db_status = st.session_state.db_status
        if "✅" in db_status:
            st.markdown(
                f'<div class="status-ok">🗄️ {db_status}</div>',
                unsafe_allow_html=True,
            )
        elif db_status == "Not loaded":
            st.markdown(
                '<div class="status-warn">🗄️ DB not initialized</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-error">🗄️ {db_status}</div>',
                unsafe_allow_html=True,
            )

        # Active Model
        model = st.session_state.active_model
        if model not in ("Not connected", "Not connected ❌", "none"):
            st.markdown(
                f'<div class="status-ok">🧠 Model: {model}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-error">🧠 LLM not connected</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Initialize Button
        if not st.session_state.system_ready:
            if st.button("🚀 Initialize System", use_container_width=True):
                initialize_system()
                st.rerun()
        else:
            st.markdown(
                '<div class="status-ok">✅ System Ready</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Rebuild DB option
        if st.session_state.system_ready:
            if st.button("🔄 Rebuild Vector DB", use_container_width=True):
                from utils.helpers import get_vectorstore_path
                vsp = get_vectorstore_path()
                if os.path.exists(vsp):
                    shutil.rmtree(vsp)
                st.session_state.system_ready = False
                st.session_state.db_status = "Not loaded"
                st.session_state.rag_chain = None
                st.rerun()

        # Clear Chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = clear_chat_history()
            st.rerun()

        st.markdown("---")

        # Help section
        st.markdown("### ℹ️ How to Use")
        st.markdown(
            """
1. Add PDFs to `documents/`
2. Click **Initialize System**
3. Ask questions about your documents
4. The bot answers from your PDFs only
            """
        )

        st.markdown("---")
        st.markdown(
            "<div style='color:#475569;font-size:0.75rem;text-align:center;'>"
            "RAG Chatbot v1.0<br>LangChain + FAISS + Ollama"
            "</div>",
            unsafe_allow_html=True,
        )


# =====================================================
# Chat Display
# =====================================================

def render_chat():
    """Render the chat history in the main area."""
    display_msgs = get_display_history(st.session_state.chat_history)

    if not display_msgs:
        # Welcome message when chat is empty
        st.markdown(
            """
            <div style="text-align:center;padding:3rem;color:#475569;">
                <div style="font-size:3rem;margin-bottom:1rem;">💬</div>
                <div style="font-size:1.1rem;font-weight:500;color:#94a3b8;">
                    Ask anything about your documents
                </div>
                <div style="font-size:0.85rem;margin-top:0.5rem;">
                    Initialize the system using the sidebar, then type your question below.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Render each message
    for role, content in display_msgs:
        if role == "human":
            st.markdown(
                f'<div class="user-label">You</div>'
                f'<div class="user-bubble">{content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="bot-label">🤖 Assistant</div>'
                f'<div class="bot-bubble">{content}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("")  # spacing


# =====================================================
# Main App
# =====================================================

def main():
    # Initialize session state variables
    init_session_state()

    # Render sidebar
    render_sidebar()

    # ---- Header ----
    st.markdown(
        '<div class="app-title">🤖 RAG Document Chatbot</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-subtitle">'
        'Ask questions about your PDF documents — powered by LangChain, FAISS & Ollama'
        '</div>',
        unsafe_allow_html=True,
    )

    # ---- Error Banner ----
    if st.session_state.error_message:
        st.error(st.session_state.error_message)

    st.markdown("---")

    # ---- Chat Area ----
    chat_container = st.container()
    with chat_container:
        render_chat()

    st.markdown("---")

    # ---- Input Area ----
    if not st.session_state.system_ready:
        st.info(
            "👈 Click **Initialize System** in the sidebar to get started. "
            "Make sure Ollama is running and PDFs are in the `documents/` folder."
        )
    else:
        col1, col2 = st.columns([8, 1])

        with col1:
            user_input = st.text_input(
                label="Your question",
                placeholder="Ask something about your documents...",
                label_visibility="collapsed",
                key="user_input",
            )
        with col2:
            send_clicked = st.button("Send ➤", use_container_width=True)

        # Process question when user clicks Send or presses Enter
        if send_clicked and user_input:
            if not user_input.strip():
                st.warning("⚠️ Please enter a question.")
            else:
                with st.spinner("🤔 Thinking..."):
                    try:
                        answer = ask_question(
                            chain=st.session_state.rag_chain,
                            question=user_input,
                            chat_history=st.session_state.chat_history,
                        )

                        # Update chat history
                        st.session_state.chat_history = add_message_to_history(
                            st.session_state.chat_history,
                            human_message=user_input,
                            ai_message=answer,
                        )

                        # Rerun to refresh the chat display
                        st.rerun()

                    except Exception as e:
                        st.error(
                            f"❌ An error occurred: {e}\n\n"
                            "Try reinitializing the system from the sidebar."
                        )


# =====================================================
# Entry Point
# =====================================================
if __name__ == "__main__":
    main()

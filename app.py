import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI


# ============================================================
# CONFIG
# ============================================================

load_dotenv()

st.set_page_config(
    page_title="ATC Trainee Copilot",
    page_icon="✈️",
    layout="wide",
)

DATA_DIR = os.getenv(
    "ATC_DATA_DIR",
    "data",
)

DB_DIR = os.getenv(
    "ATC_DB_DIR",
    "flight_db",
)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = os.getenv(
    "ATC_LLM_MODEL",
    "gpt-4o-mini",
)

API_KEY = (
    os.getenv("OPENAI_API_KEY")
    or st.secrets.get("OPENAI_API_KEY", None)
)


# ============================================================
# CUSTOM UI
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #f5f8fb;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #123047;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #607585;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .top-card {
        background: linear-gradient(
            135deg,
            #ffffff,
            #eaf5fb
        );
        border: 1px solid #d8e5ec;
        border-radius: 18px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 5px 18px rgba(20, 55, 75, 0.05);
    }

    .metric-card {
        background: white;
        border: 1px solid #dce7ed;
        border-radius: 14px;
        padding: 16px;
        min-height: 92px;
        box-shadow: 0 3px 12px rgba(20, 55, 75, 0.04);
    }

    .metric-label {
        color: #728594;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .metric-value {
        color: #123047;
        font-size: 24px;
        font-weight: 800;
        margin-top: 7px;
    }

    .answer-card {
        background: white;
        border-left: 5px solid #147aa6;
        border-top: 1px solid #dce7ed;
        border-right: 1px solid #dce7ed;
        border-bottom: 1px solid #dce7ed;
        border-radius: 14px;
        padding: 22px;
        margin-top: 15px;
        box-shadow: 0 4px 16px rgba(20, 55, 75, 0.05);
    }

    .answer-label {
        color: #147aa6;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.3px;
        margin-bottom: 10px;
    }

    .source-title {
        color: #123047;
        font-size: 19px;
        font-weight: 800;
        margin-top: 25px;
        margin-bottom: 10px;
    }

    .status {
        display: inline-block;
        background: #e7f7ef;
        color: #17704c;
        border: 1px solid #c7e9d8;
        border-radius: 20px;
        padding: 6px 11px;
        font-size: 12px;
        font-weight: 700;
    }

    .warning-note {
        background: #fff8e8;
        border: 1px solid #f0dfae;
        color: #765c19;
        border-radius: 12px;
        padding: 12px 15px;
        font-size: 13px;
        margin-top: 15px;
    }

    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# KNOWLEDGE BASE
# ============================================================

@st.cache_resource(show_spinner="Loading ATC knowledge base...")
def load_knowledge_base():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )

    db_path = Path(DB_DIR)
    pdf_path = Path(DATA_DIR)

    # --------------------------------------------------------
    # Load existing Chroma database
    # --------------------------------------------------------

    if db_path.exists() and any(db_path.iterdir()):

        vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory=str(db_path),
        )

    else:

        if not pdf_path.exists():
            return None, None, 0, 0

        documents = PyPDFDirectoryLoader(
            str(pdf_path)
        ).load()

        if not documents:
            return None, None, 0, 0

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=200,
        )

        chunks = splitter.split_documents(
            documents
        )

        vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory=str(db_path),
        )

        vector_store.add_documents(
            chunks
        )

        return (
            vector_store,
            chunks,
            len(documents),
            len(chunks),
        )

    # --------------------------------------------------------
    # Reload PDFs for BM25
    # BM25 documents are not persisted in Chroma
    # --------------------------------------------------------

    if pdf_path.exists():

        documents = PyPDFDirectoryLoader(
            str(pdf_path)
        ).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=200,
        )

        chunks = splitter.split_documents(
            documents
        )

        return (
            vector_store,
            chunks,
            len(documents),
            len(chunks),
        )

    return vector_store, None, 0, 0


# ============================================================
# HYBRID RETRIEVER
# ============================================================

def build_retriever(
    vector_store,
    chunks,
):
    """
    ATC retrieval:
    Chroma MMR semantic search + BM25 keyword search.
    This function is intentionally NOT cached because
    Chroma objects are not safely hashable by Streamlit.
    """

    dense = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20,
            "lambda_mult": 0.7,
        },
    )

    if chunks:

        bm25 = BM25Retriever.from_documents(
            documents=chunks
        )

        bm25.k = 5

        return EnsembleRetriever(
            retrievers=[
                dense,
                bm25,
            ],
            weights=[
                0.4,
                0.6,
            ],
        )

    return dense


# ============================================================
# LLM ANSWER
# ============================================================

def answer_question(
    question,
    retrieved_docs,
):

    context = "\n\n".join(
        f"""
[Source: {Path(
    str(doc.metadata.get("source", "Unknown"))
).name}
Page: {
    doc.metadata.get("page", "Not specified")
}]

{doc.page_content}
"""
        for doc in retrieved_docs
    )

    prompt = f"""
You are an ATC Trainee Copilot.

Your purpose is to help Air Traffic Control trainees
understand aviation procedures, terminology,
phraseology, clearances, and concepts using the
provided aviation knowledge base.

QUESTION
--------
{question}

RETRIEVED AVIATION INFORMATION
------------------------------
{context}

INSTRUCTIONS
------------
1. Use ONLY the retrieved aviation information.
2. Do not use outside knowledge.
3. Do not invent procedures, phraseology,
   frequencies, rules, or operational information.
4. If the answer is not supported by the retrieved
   documents, clearly say that the information was
   not found in the provided ATC knowledge base.
5. Give a clear and concise explanation.
6. If relevant, mention the source document and page.
7. Preserve official terminology and phraseology
   when it appears in the source.
8. This system is for learning/reference only and
   must not replace official operational procedures.

RESPONSE FORMAT
---------------
### Answer
Give the answer clearly.

### Key Points
- Important point 1
- Important point 2
- Important point 3

### Source
Mention the supporting document/page when available.
"""

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=API_KEY,
        temperature=0,
    )

    return llm.invoke(prompt).content


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:white;">
            ✈️ ATC COPILOT
        </h2>

        <p style="color:#b9ccd8;">
            Aviation RAG Learning Assistant
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("### System")

    st.success("Knowledge Base Online")

    st.info("Hybrid Retrieval Enabled")

    st.info("BGE Embeddings")

    st.info("GPT-4o-mini")

    st.markdown("---")

    st.markdown("### Retrieval Settings")

    top_k = st.slider(
        "Number of sources",
        min_value=1,
        max_value=8,
        value=5,
    )

    st.markdown("---")

    st.markdown(
        """
        **Retrieval Architecture**

        • Semantic Search — ChromaDB  
        • Keyword Search — BM25  
        • Fusion — Ensemble Retriever  
        • Embeddings — BGE  
        • LLM — GPT-4o-mini
        """
    )

    st.markdown("---")

    st.caption(
        "Always verify operational information "
        "against official aviation publications."
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="top-card">

        <div class="main-title">
            ✈️ ATC Trainee Copilot
        </div>

        <div class="subtitle">
            Retrieval-Augmented AI Assistant for
            Air Traffic Control Training
        </div>

        <span class="status">
            ● KNOWLEDGE BASE ONLINE
        </span>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD SYSTEM
# ============================================================

vector_store, chunks, doc_count, chunk_count = (
    load_knowledge_base()
)


if not API_KEY:

    st.error(
        "OPENAI_API_KEY is not configured."
    )

    st.info(
        "Add OPENAI_API_KEY=your_new_key "
        "to the .env file."
    )

    st.stop()


if not vector_store:

    st.error(
        "ATC knowledge base could not be loaded."
    )

    st.caption(
        f"PDF folder: {DATA_DIR}"
    )

    st.caption(
        f"Chroma folder: {DB_DIR}"
    )

    st.stop()


# ============================================================
# DASHBOARD METRICS
# ============================================================

c1, c2, c3, c4 = st.columns(4)


with c1:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                SOURCE DOCUMENTS
            </div>

            <div class="metric-value">
                {doc_count}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with c2:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                TEXT CHUNKS
            </div>

            <div class="metric-value">
                {chunk_count:,}
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with c3:

    st.markdown(
        """
        <div class="metric-card">

            <div class="metric-label">
                RETRIEVAL
            </div>

            <div class="metric-value">
                HYBRID
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


with c4:

    st.markdown(
        """
        <div class="metric-card">

            <div class="metric-label">
                MODEL
            </div>

            <div class="metric-value">
                GPT-4o
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# QUESTION FORM
# ============================================================

st.markdown(
    "## Ask ATC Copilot"
)

st.caption(
    "Ask questions about ATC procedures, "
    "phraseology, aviation terminology, "
    "clearances, or training concepts."
)


with st.form("atc_form"):

    question = st.text_area(
        "ATC Question",
        placeholder=(
            "Example: What is ATIS and what "
            "information does it provide?"
        ),
        height=120,
    )

    submitted = st.form_submit_button(
        "✈️ ASK ATC COPILOT",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

st.markdown("### 💡 Example Questions")

q1, q2, q3 = st.columns(3)


with q1:

    st.info(
        "What is ATIS?"
    )


with q2:

    st.info(
        "What is a transponder?"
    )


with q3:

    st.info(
        "Explain runway crossing "
        "phraseology."
    )


# ============================================================
# PROCESS QUESTION
# ============================================================

if submitted:

    if not question.strip():

        st.warning(
            "Please enter an ATC question."
        )

        st.stop()

    # --------------------------------------------------------
    # Build retriever
    # IMPORTANT:
    # No @st.cache_resource here.
    # Therefore Streamlit never hashes Chroma.
    # --------------------------------------------------------

    retriever = build_retriever(
        vector_store,
        chunks,
    )

    # --------------------------------------------------------
    # Retrieve
    # --------------------------------------------------------

    with st.spinner(
        "Searching ATC knowledge base..."
    ):

        docs = retriever.invoke(
            question
        )

    if not docs:

        st.warning(
            "No relevant information was found "
            "in the ATC knowledge base."
        )

        st.stop()

    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    with st.spinner(
        "Generating grounded ATC response..."
    ):

        answer = answer_question(
            question,
            docs[:top_k],
        )

    # --------------------------------------------------------
    # Answer
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="answer-card">

            <div class="answer-label">
                ATC COPILOT RESPONSE
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(answer)

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    st.markdown(
        '<div class="source-title">📚 Retrieved Evidence</div>',
        unsafe_allow_html=True,
    )

    for i, doc in enumerate(
        docs[:top_k],
        start=1,
    ):

        source = Path(
            str(
                doc.metadata.get(
                    "source",
                    "Unknown",
                )
            )
        ).name

        page = doc.metadata.get(
            "page"
        )

        if isinstance(page, int):

            source_text = (
                f"{source} — Page {page + 1}"
            )

        else:

            source_text = source

        with st.expander(
            f"{i}. {source_text}",
            expanded=(i == 1),
        ):

            st.caption(
                source_text
            )

            st.write(
                doc.page_content
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "ATC Trainee Copilot • "
    "Hybrid RAG System • "
    "ChromaDB + BM25 + BGE + GPT-4o-mini"
)
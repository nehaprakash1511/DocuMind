
import streamlit as st
import psutil
import plotly.graph_objects as go

from datetime import datetime

from src.ingestion.document_loader import extract_document
from src.preprocessing.chunker import (
    chunk_documents,
    get_chunk_statistics
)
from src.retrieval.hybrid_search import HybridRetriever
from src.generation.answer_engine import generate_grounded_answer
from src.generation.conversation_memory import ConversationMemory


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="DocuMind | Enterprise Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --background: #0b0d1b;
    --panel: #14172b;
    --panel2: #1b1e36;
    --purple: #9575ff;
    --pink: #ed79c9;
    --text: #f5f3ff;
    --muted: #a6a5c0;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, #302052 0%, transparent 36%),
        radial-gradient(ellipse at 95% 15%, #352044 0%, transparent 30%),
        var(--background);
    color: var(--text);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

p, label, li {
    color: #dedbed;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #15152b, #21162f);
    border-right: 1px solid #39304f;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1c1c38, #27203c);
    border: 1px solid #40355c;
    padding: 19px;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #c2b8db !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stButton > button {
    border: 1px solid #a78bfa;
    border-radius: 11px;
    background: linear-gradient(100deg, #7855e9, #c45ba9);
    color: white;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover {
    border-color: #f0a3e1;
    color: white;
    filter: brightness(1.12);
}

.stTextInput input, .stTextArea textarea {
    background: #191a30 !important;
    color: white !important;
    border: 1px solid #494061 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] {
    background: #19182d;
    border: 1px dashed #9877e9;
    border-radius: 14px;
    padding: 12px;
}

div[data-testid="stExpander"] {
    background: #17182d;
    border: 1px solid #39324f;
    border-radius: 12px;
}

.doc-card {
    background: linear-gradient(140deg, #1b1b35, #29203d);
    border: 1px solid #493b65;
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 15px;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #584575;
    border-radius: 22px;
    background: linear-gradient(110deg,
        rgba(110, 75, 180, .27),
        rgba(192, 83, 157, .19),
        rgba(40, 39, 77, .45));
    margin-bottom: 25px;
}

.hero-label {
    color: #e6b5f0;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    color: white;
    margin-top: 8px;
}

.hero-subtitle {
    color: #d2c9e9;
    font-size: 15px;
    margin-top: 8px;
}

.small-muted {
    color: #aaa4c2;
    font-size: 13px;
}

.status-dot {
    color: #8ee7bb;
    font-weight: 700;
}

section[data-testid="stChatMessage"] {
    background: rgba(29, 27, 51, .76);
    border: 1px solid #39314f;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 10px;
}

hr {
    border-color: #38304e;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "last_evidence" not in st.session_state:
    st.session_state.last_evidence = []


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def format_size(size_bytes):
    if size_bytes >= 1024 ** 3:
        return f"{size_bytes / (1024 ** 3):.2f} GB"
    if size_bytes >= 1024 ** 2:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    return f"{size_bytes / 1024:.1f} KB"


def clear_workspace():
    st.session_state.retriever = None
    st.session_state.memory.clear()
    st.session_state.chat_messages = []
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.document_names = []
    st.session_state.last_evidence = []


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("## 🧠 DocuMind")
    st.caption("ENTERPRISE DOCUMENT INTELLIGENCE")

    st.divider()

    st.markdown("### Workspace")

    if st.session_state.retriever:
        st.markdown(
            '<span class="status-dot">● Knowledge base ready</span>',
            unsafe_allow_html=True
        )
        st.caption(
            f"{len(st.session_state.document_names)} documents indexed"
        )
    else:
        st.markdown("○ No documents indexed")
        st.caption("Upload documents to begin.")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select workspace",
        ["Overview", "Document Studio", "AI Assistant", "System Insights"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Intelligence engine")

    st.caption("Embedding model")
    st.code("all-MiniLM-L6-v2")

    st.caption("Retrieval architecture")
    st.write("Semantic + BM25 Hybrid Search")

    st.caption("Execution")
    st.write("Local CPU processing")

    st.divider()

    if st.button("Reset entire workspace", use_container_width=True):
        clear_workspace()
        st.rerun()

    st.caption("DocuMind • Local document intelligence")


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-label">ENTERPRISE KNOWLEDGE INTELLIGENCE</div>
    <div class="hero-title">Your documents. One intelligence layer.</div>
    <div class="hero-subtitle">
        Transform complex documents into searchable knowledge.
        Ask questions, discover evidence and explore information
        with source-aware AI assistance.
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------

if page == "Overview":

    st.subheader("Workspace overview")
    st.caption("Your document intelligence command centre.")

    total_docs = len(st.session_state.document_names)
    total_chunks = len(st.session_state.chunks)
    total_messages = len(st.session_state.chat_messages)

    memory_usage = psutil.virtual_memory()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Documents", total_docs)
    c2.metric("Indexed chunks", total_chunks)
    c3.metric("Conversations", total_messages)
    c4.metric("RAM usage", f"{memory_usage.percent}%")

    st.markdown("---")

    left, right = st.columns([1.25, 1])

    with left:
        st.markdown("### Start with your documents")

        st.markdown("""
        <div class="doc-card">
            <h3>📚 Build your knowledge base</h3>
            <p>Upload multiple PDF and Word documents.</p>
            <p>Extract document content and organize it into searchable chunks.</p>
            <p>Build a local semantic and keyword search index.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Document Studio", use_container_width=True):
            st.session_state.navigate_to_studio = True
            st.rerun()

    with right:
        st.markdown("### Intelligence capabilities")

        capabilities = [
            ("🔎", "Hybrid retrieval", "Search by meaning and keywords."),
            ("📌", "Source citations", "Trace answers to document evidence."),
            ("💬", "Conversation memory", "Keep recent conversation history."),
            ("🔐", "Local processing", "Run retrieval and extraction locally.")
        ]

        for icon, title, description in capabilities:
            st.markdown(
                f"**{icon} {title}**  \n"
                f"<span class='small-muted'>{description}</span>",
                unsafe_allow_html=True
            )

    st.markdown("---")
    st.markdown("### Recent workspace activity")

    if st.session_state.document_names:
        for name in st.session_state.document_names:
            st.write(f"📄 {name}")
    else:
        st.info("No documents yet. Visit Document Studio to upload files.")


# ---------------------------------------------------------
# DOCUMENT STUDIO
# ---------------------------------------------------------

elif page == "Document Studio":

    st.subheader("Document Studio")
    st.caption(
        "Upload, extract, organize and index your enterprise knowledge."
    )

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF and Word DOCX."
    )

    st.caption(
        "PDF pages and Word paragraph/table locations are preserved "
        "for source references."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        chunk_size = st.selectbox(
            "Chunk size (words)",
            [120, 180, 250, 300],
            index=1
        )

    with col2:
        overlap = st.selectbox(
            "Chunk overlap (words)",
            [20, 35, 50],
            index=1
        )

    if st.button(
        "⚡ Process and index documents",
        use_container_width=True,
        disabled=not uploaded_files
    ):

        all_documents = []
        errors = []

        progress = st.progress(0)
        status = st.empty()

        for index, uploaded_file in enumerate(uploaded_files):

            status.write(
                f"Reading {uploaded_file.name}..."
            )

            try:
                extracted = extract_document(
                    uploaded_file.getvalue(),
                    uploaded_file.name
                )

                all_documents.extend(extracted)

            except Exception as error:
                errors.append(
                    f"{uploaded_file.name}: {error}"
                )

            progress.progress(
                (index + 1) / len(uploaded_files)
            )

        if all_documents:

            status.write("Creating intelligent text chunks...")

            generated_chunks = chunk_documents(
                all_documents,
                chunk_size=chunk_size,
                overlap=overlap
            )

            try:
                status.write(
                    "Building semantic and keyword search indexes..."
                )

                new_retriever = HybridRetriever()
                new_retriever.build_index(generated_chunks)

                st.session_state.documents = all_documents
                st.session_state.chunks = generated_chunks
                st.session_state.document_names = list(
                    dict.fromkeys(
                        doc["source"] for doc in all_documents
                    )
                )
                st.session_state.retriever = new_retriever

                st.session_state.memory.clear()
                st.session_state.chat_messages = []
                st.session_state.last_evidence = []

                status.success(
                    "Your knowledge base is ready!"
                )

                st.success(
                    f"Successfully indexed "
                    f"{len(st.session_state.document_names)} documents "
                    f"and {len(generated_chunks)} chunks."
                )

            except Exception as error:
                status.error(
                    f"Index creation failed: {error}"
                )

        else:
            status.error("No readable document content was extracted.")

        for error in errors:
            st.warning(error)

    if st.session_state.documents:

        st.markdown("---")
        st.markdown("### Indexed documents")

        stats = get_chunk_statistics(
            st.session_state.chunks
        )

        a, b, c = st.columns(3)
        a.metric("Total documents", len(st.session_state.document_names))
        b.metric("Text chunks", stats["total_chunks"])
        c.metric("Extracted words", f"{stats['total_words']:,}")

        for filename in st.session_state.document_names:

            matching = [
                item for item in st.session_state.documents
                if item["source"] == filename
            ]

            with st.expander(f"📄 {filename}"):

                st.write(
                    f"Extracted sections: {len(matching)}"
                )

                st.write(
                    f"Document type: {matching[0]['file_type']}"
                )

                st.write(
                    matching[0]["text"][:1000]
                )


# ---------------------------------------------------------
# AI ASSISTANT
# ---------------------------------------------------------

elif page == "AI Assistant":

    st.subheader("DocuMind AI Assistant")
    st.caption(
        "Ask questions and explore evidence from your indexed documents."
    )

    if st.session_state.retriever is None:

        st.warning(
            "Your knowledge base is empty. "
            "Upload and index documents in Document Studio first."
        )

    else:

        col1, col2 = st.columns([4, 1])

        with col1:
            st.success(
                f"Connected to {len(st.session_state.document_names)} documents"
            )

        with col2:
            if st.button("Clear chat"):
                st.session_state.memory.clear()
                st.session_state.chat_messages = []
                st.session_state.last_evidence = []
                st.rerun()

        # Display conversation history.
        for message in st.session_state.chat_messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message.get("citations"):
                    st.caption(
                        "Sources: " + " • ".join(message["citations"])
                    )

        question = st.chat_input(
            "Ask anything about your uploaded documents..."
        )

        if question:

            st.session_state.chat_messages.append({
                "role": "user",
                "content": question,
                "citations": []
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and examining evidence..."
                ):

                    try:
                        retrieved = st.session_state.retriever.search(
                            question,
                            top_k=6
                        )

                        result = generate_grounded_answer(
                            question,
                            retrieved
                        )

                        st.markdown(result["answer"])

                        if result["supported"]:
                            st.caption(
                                "Sources: "
                                + " • ".join(result["citations"])
                            )

                        st.session_state.memory.add_exchange(
                            question,
                            result["answer"],
                            result["citations"]
                        )

                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "citations": result["citations"]
                        })

                        st.session_state.last_evidence = retrieved

                    except Exception as error:

                        error_message = (
                            "I encountered an issue while searching "
                            "your documents. Please try again. "
                            f"Details: {error}"
                        )

                        st.error(error_message)

                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": error_message,
                            "citations": []
                        })

        if st.session_state.last_evidence:

            st.markdown("---")
            st.markdown("### Retrieved evidence")

            for item in st.session_state.last_evidence:

                page_label = (
                    f"Page {item['page']}"
                    if item.get("page") is not None
                    else item.get("locator", "Document section")
                )

                with st.expander(
                    f"📌 {item['source']} • {page_label} "
                    f"• Score {item['relevance_score']:.3f}"
                ):

                    st.write(item["text"])

                    st.caption(
                        f"Semantic similarity: {item['semantic_score']:.3f}"
                    )

                    st.caption(
                        f"Keyword score: {item['keyword_score']:.3f}"
                    )

        if st.session_state.chat_messages:

            conversation_text = "\n\n".join(
                f"{message['role'].upper()}: {message['content']}"
                for message in st.session_state.chat_messages
            )

            st.download_button(
                "Download conversation",
                conversation_text,
                file_name="documind_conversation.txt",
                mime="text/plain"
            )


# ---------------------------------------------------------
# SYSTEM INSIGHTS
# ---------------------------------------------------------

elif page == "System Insights":

    st.subheader("System Insights")
    st.caption(
        "Live local resource monitoring and retrieval statistics."
    )

    memory = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.5)
    disk = psutil.disk_usage("/")

    a, b, c = st.columns(3)

    a.metric("CPU utilization", f"{cpu}%")
    b.metric("RAM utilization", f"{memory.percent}%")
    c.metric("Available memory", format_size(memory.available))

    left, right = st.columns(2)

    with left:

        st.markdown("### CPU utilization")

        cpu_chart = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=cpu,
                title={"text": "CPU usage"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#a78bfa"},
                    "steps": [
                        {"range": [0, 50], "color": "#252442"},
                        {"range": [50, 80], "color": "#49345e"},
                        {"range": [80, 100], "color": "#703d70"}
                    ]
                }
            )
        )

        cpu_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            height=280
        )

        st.plotly_chart(cpu_chart, use_container_width=True)

    with right:

        st.markdown("### Memory utilization")

        memory_chart = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=memory.percent,
                title={"text": "RAM usage"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e879c6"},
                    "steps": [
                        {"range": [0, 50], "color": "#252442"},
                        {"range": [50, 80], "color": "#49345e"},
                        {"range": [80, 100], "color": "#703d70"}
                    ]
                }
            )
        )

        memory_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            height=280
        )

        st.plotly_chart(memory_chart, use_container_width=True)

    st.markdown("---")

    st.markdown("### Retrieval engine statistics")

    if st.session_state.retriever:

        info = st.session_state.retriever.get_index_info()

        x, y, z = st.columns(3)

        x.metric("Indexed chunks", info["indexed_chunks"])
        y.metric("Vector dimensions", info["embedding_dimensions"])
        z.metric("Semantic weight", f"{info['semantic_weight']:.0%}")

        st.write(
            f"Keyword weight: {info['keyword_weight']:.0%}"
        )

        st.success("Search index is ready.")

    else:
        st.info("Index a document collection to view retrieval statistics.")

    st.markdown("---")

    st.markdown("### Storage")

    st.metric("Available disk space", format_size(disk.free))
    st.metric("Total disk space", format_size(disk.total))


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#a6a0bd; padding:10px;">
        <b>DOCUMIND</b> · Enterprise Retrieval-Augmented Document Intelligence
        <br>
        <span style="font-size:12px;">
        Local extraction · Semantic retrieval · Evidence-based answers
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

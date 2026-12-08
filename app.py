
"""Sina — Your Study Companion | Monochrome Streamlit workspace."""

import hashlib
import html
import re

import streamlit as st

from backend.rag_engine import (
    RagError,
    create_chat_engine,
    delete_document,
    ingest_pdf,
    is_configured,
    list_documents,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Sina — Your Study Companion",
    page_icon="▣",
    layout="wide",
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

st.session_state.setdefault("messages", [])
st.session_state.setdefault("chat_engine", None)
st.session_state.setdefault("processed_uploads", set())


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def filename_label(name: str) -> str:
    """Turn a filename into a compact academic-looking label."""
    return re.sub(r"\.[^.]+$", "", name).replace("_", " ").upper()


def extract_sources(response) -> list[dict]:
    """Extract source filenames and page numbers from a RAG response."""

    sources = []

    for source in getattr(response, "source_nodes", []):
        metadata = source.node.metadata

        sources.append({
            "name": metadata.get("file_name", "Unknown document"),
            "page": metadata.get("page_label", "Unknown"),
        })

    return sources


def get_chat_engine():
    """Create the chat engine once per Streamlit session."""

    if st.session_state.chat_engine is None:
        st.session_state.chat_engine = create_chat_engine()

    return st.session_state.chat_engine


def reset_chat_engine():
    """Discard the existing engine after knowledge-base changes."""

    st.session_state.chat_engine = None


# --------------------------------------------------
# CUSTOM STYLES
# --------------------------------------------------

def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Libre+Baskerville:wght@400;700&display=swap');

        :root {
            --ink:#111111;
            --paper:#f5f5f0;
            --white:#ffffff;
            --muted:#454541;
        }

        * { box-sizing: border-box; }

        .stApp {
            background:var(--paper);
            color:var(--ink);
        }

        .stApp, .stApp input, .stApp textarea, .stApp button {
            font-family:'DM Mono', monospace;
        }

        #MainMenu, footer, header { visibility:hidden; }

        .block-container {
            max-width:1420px;
            padding:1.4rem 2rem 6.4rem;
        }

        [data-testid="stSidebar"] {
            background:var(--white);
            border-right:2px solid var(--ink);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding:1.4rem 1rem;
        }

        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarCollapsedControl"] {
            visibility:visible!important;
            color:var(--white)!important;
            background:var(--ink)!important;
            border:1px solid var(--ink)!important;
            border-radius:0!important;
            opacity:1!important;
        }

        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="stSidebarCollapsedControl"] svg {
            fill:var(--white)!important;
            color:var(--white)!important;
        }

        .brand {
            background:var(--ink);
            color:var(--white);
            padding:16px;
            border:2px solid var(--ink);
            font-size:16px;
            font-weight:500;
            letter-spacing:-.6px;
            line-height:1.25;
        }

        .brand-sub {
            display:block;
            font-size:9px;
            letter-spacing:1px;
            margin-top:8px;
            color:#f0f0ea;
        }

        .eyebrow {
            color:var(--ink)!important;
            font-size:10px;
            letter-spacing:1px;
            font-weight:500;
            margin:24px 0 8px;
            opacity:1!important;
        }

        .rule {
            height:1px;
            background:var(--ink);
            margin:10px 0 0;
        }

        .status {
            display:flex;
            gap:7px;
            align-items:center;
            margin-top:25px;
            font-size:10px;
            color:var(--muted)!important;
            opacity:1!important;
        }

        .status-dot {
            width:8px;
            height:8px;
            background:var(--ink);
            display:inline-block;
        }

        .workspace-head {
            display:flex;
            justify-content:space-between;
            align-items:end;
            border-bottom:2px solid var(--ink);
            padding-bottom:12px;
            margin-bottom:34px;
        }

        .workspace-head h1 {
            margin:0;
            font-size:17px;
            letter-spacing:-.5px;
            font-weight:500;
        }

        .workspace-head p {
            margin:0;
            color:var(--muted)!important;
            font-size:10px;
            text-transform:uppercase;
            opacity:1!important;
        }

        .welcome {
            border:2px solid var(--ink);
            background:var(--white);
            min-height:410px;
            padding:clamp(28px,7vw,88px) clamp(24px,8vw,115px);
            box-shadow:8px 8px 0 var(--ink);
        }

        .welcome h2 {
            font-size:clamp(22px,3vw,36px);
            line-height:1;
            letter-spacing:-1.8px;
            margin:0;
            font-weight:500;
        }

        .welcome p {
            font-family:'Libre Baskerville',serif;
            max-width:460px;
            font-size:15px;
            line-height:1.65;
            margin:17px 0 32px;
        }

        .prompt-chip {
            display:inline-block;
            background:var(--paper);
            border:1px solid var(--ink);
            padding:9px 11px;
            margin:0 7px 8px 0;
            font-size:10px;
        }

        .user-message, .assistant-message {
            border:2px solid var(--ink);
            padding:16px 18px;
            margin:14px 0;
        }

        .user-message {
            background:var(--ink);
            color:var(--white);
            margin-left:12%;
        }

        .assistant-message {
            background:var(--white);
            margin-right:7%;
        }

        .message-label {
            font-size:9px;
            letter-spacing:1px;
            margin-bottom:10px;
            opacity:.72;
        }

        .message-body {
            font-family:'Libre Baskerville',serif;
            font-size:14px;
            line-height:1.7;
        }

        .source-box {
            border:1px solid var(--ink);
            padding:9px 12px;
            margin-top:12px;
            font-size:10px;
            font-family:'DM Mono',monospace;
        }

        .source-box summary {
            cursor:pointer;
            font-weight:500;
        }

        .source-list {
            padding-top:9px;
            color:var(--muted);
            line-height:1.7;
        }

        div[data-testid="stFileUploader"] {
            border:2px dashed var(--ink);
            padding:3px;
            background:var(--paper);
        }

        div[data-testid="stFileUploader"] section {
            padding:13px 8px;
        }

        div[data-testid="stFileUploader"] small {
            font-family:'DM Mono',monospace;
        }

        .stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius:0;
            border:2px solid var(--ink);
            background:var(--ink);
            color:var(--white);
            font-family:'DM Mono',monospace;
            font-size:11px;
            font-weight:500;
            letter-spacing:.2px;
            min-height:39px;
            box-shadow:3px 3px 0 var(--ink);
        }

        .stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background:var(--white);
            color:var(--ink);
        }

        .stTextInput input {
            border-radius:0!important;
            border:2px solid var(--ink)!important;
            background:var(--white)!important;
            font-family:'DM Mono',monospace!important;
        }

        [data-testid="stChatInputContainer"] {
            background:var(--paper)!important;
            border-top:2px solid var(--ink);
            padding:12px 0 18px;
        }

        [data-testid="stChatInput"] {
            border:2px solid var(--ink)!important;
            border-radius:0!important;
            background:var(--white)!important;
            box-shadow:5px 5px 0 var(--ink);
        }

        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] textarea::placeholder {
            font-family:'DM Mono',monospace!important;
            font-size:12px!important;
            color:var(--ink)!important;
            opacity:1!important;
        }

        [data-testid="stChatInput"] textarea {
            background:var(--white)!important;
            caret-color:var(--ink)!important;
        }

        [data-testid="stChatInput"] button {
            background:var(--ink)!important;
            border-radius:0!important;
            color:var(--white)!important;
        }

        [data-testid="stChatInput"] svg {
            fill:var(--white)!important;
        }

        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="base-input"],
        [data-testid="stChatInput"] [data-baseweb="textarea"] {
            background:var(--white)!important;
        }

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color:var(--muted)!important;
            opacity:1!important;
        }

        .doc-row {
            border:1px solid var(--ink);
            padding:9px;
            margin-bottom:7px;
            font-size:10px;
            background:var(--white);
            overflow-wrap:anywhere;
        }

        @media (max-width: 700px) {
            .block-container {
                padding:1rem 1rem 6rem;
            }

            .workspace-head {
                margin-bottom:22px;
            }

            .workspace-head p {
                display:none;
            }

            .welcome {
                min-height:360px;
                box-shadow:5px 5px 0 var(--ink);
            }

            .user-message {
                margin-left:4%;
            }

            .assistant-message {
                margin-right:0;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# MESSAGE DISPLAY
# --------------------------------------------------

def display_message(
    role: str,
    content: str,
    sources: list[dict] | None = None,
) -> None:

    css_class = "user-message" if role == "user" else "assistant-message"
    label = "YOU" if role == "user" else "SINA"

    safe_content = html.escape(content).replace("\n", "<br>")

    st.markdown(
        f'<section class="{css_class}">'
        f'<div class="message-label">{label}</div>'
        f'<div class="message-body">{safe_content}</div>'
        f'</section>',
        unsafe_allow_html=True,
    )

    if sources:
        items = "".join(
            f"<div>— {html.escape(s['name'])} / PAGE {html.escape(str(s['page']))}</div>"
            for s in sources
        )

        st.markdown(
            f'<details class="source-box">'
            f'<summary>RETRIEVED SOURCES [{len(sources)}]</summary>'
            f'<div class="source-list">{items}</div>'
            f'</details>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------
# APPLICATION UI
# --------------------------------------------------

inject_styles()

with st.sidebar:

    st.markdown(
        '<div class="brand">'
        'SINA<br>YOUR STUDY COMPANION'
        '<span class="brand-sub">'
        'ACADEMIC RETRIEVAL SYSTEM / 01'
        '</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">DOCUMENT LIBRARY</div>'
        '<div class="rule"></div>',
        unsafe_allow_html=True,
    )

    uploads = st.file_uploader(
        "ADD PDF MATERIAL",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploads:

        for upload in uploads:

            file_hash = hashlib.sha256(upload.getvalue()).hexdigest()

            if file_hash in st.session_state.processed_uploads:
                continue

            try:
                with st.spinner(f"INDEXING {upload.name.upper()}..."):
                    ingest_pdf(upload)

                st.session_state.processed_uploads.add(file_hash)

                # The knowledge base changed, so reset the old index.
                reset_chat_engine()

            except RagError as error:
                st.error(str(error))
                break

    documents = list_documents()

    if documents:

        for document in documents:

            left, right = st.columns([5, 1])

            with left:
                st.markdown(
                    f'<div class="doc-row">'
                    f'{filename_label(document["name"])}'
                    f' · {document["pages"]} PAGES'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with right:

                if st.button(
                    "×",
                    key=f"delete-{document['id']}",
                    help=f"Delete {document['name']}",
                ):

                    delete_document(document["id"])

                    reset_chat_engine()

                    st.rerun()

    else:
        st.caption("NO DOCUMENTS INDEXED")

    status = (
        "GEMINI CONNECTED · READY"
        if is_configured()
        else "ADD GEMINI_API_KEY TO .ENV"
    )

    st.markdown(
        f'<div class="status">'
        f'<span class="status-dot"></span>{status}'
        f'</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# MAIN WORKSPACE
# --------------------------------------------------

st.markdown(
    '<div class="workspace-head">'
    '<h1>SINA, YOUR STUDY COMPANION</h1>'
    '<p>Document-grounded academic assistance</p>'
    '</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------

if not st.session_state.messages:

    st.markdown(
        """
        <main class="welcome">
          <h2>SINA, YOUR<br>STUDY COMPANION</h2>
          <p>YOUR ACADEMIC MATERIALS. ONE CONVERSATION AWAY.</p>
          <span class="prompt-chip">EXPLAIN A CONCEPT FROM MY NOTES.</span>
          <span class="prompt-chip">SUMMARIZE A LECTURE.</span>
          <span class="prompt-chip">GENERATE PRACTICE QUESTIONS.</span>
        </main>
        """,
        unsafe_allow_html=True,
    )

else:

    for message in st.session_state.messages:

        display_message(
            message["role"],
            message["content"],
            message.get("sources"),
        )


# --------------------------------------------------
# CHAT INPUT AND BACKEND CONNECTION
# --------------------------------------------------

question = st.chat_input("ASK A QUESTION ABOUT YOUR MATERIALS...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    try:

        if not is_configured():
            raise RagError("Gemini is not configured. Check your API key.")

        if not list_documents():
            raise RagError(
                "No study materials have been uploaded yet. "
                "Add a PDF from the document library first."
            )

        with st.spinner("SINA IS READING YOUR MATERIALS..."):

            # Get the existing conversational RAG engine.
            chat_engine = get_chat_engine()

            # Send the question to the backend.
            response = chat_engine.chat(question)

            # Extract answer and source metadata.
            answer = str(response)
            source_list = extract_sources(response)

    except RagError as error:

        answer = str(error)
        source_list = []

    except Exception as error:

        answer = f"Something went wrong: {error}"
        source_list = []

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": source_list,
    })

    st.rerun()

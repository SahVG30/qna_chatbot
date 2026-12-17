"""Streamlit UI for the QuickChat agent."""

import hashlib
import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from quickchat.agent import build_agent
from quickchat.pdf_search import embed_chunks, load_embedding_model, load_pdf_chunks
from quickchat.storage import load_chat, save_chat
from quickchat.tools import build_tools


load_dotenv()
st.set_page_config(page_title="QuickChat: AI Research & Document Assistant", page_icon="⚡")
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        max-width: 860px;
        padding-top: 2rem;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 14px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.7rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.16);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("GROQ_API_KEY") or not os.getenv("SERPER_API_KEY"):
    st.info("Add GROQ_API_KEY and SERPER_API_KEY to your .env file, then restart the app.")
    st.stop()

# Keep the chat and agent memory across Streamlit reruns.
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
if "history" not in st.session_state or "thread_id" not in st.session_state:
    st.session_state.thread_id, st.session_state.history = load_chat()
if "memory_ready" not in st.session_state:
    st.session_state.memory_ready = False

# Let the user upload PDFs or start a fresh conversation.
with st.sidebar:
    st.title("Workspace")
    st.caption("Upload PDFs to ask questions about them.")
    uploaded_pdfs = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.memory = InMemorySaver()
        st.session_state.memory_ready = False
        save_chat(st.session_state.thread_id, st.session_state.history)
        st.rerun()

# Read and embed PDFs only when the uploaded files change.
pdf_chunks = []
pdf_embeddings = None
embedding_model = None
pdf_names = []

if uploaded_pdfs:
    pdf_names = [pdf.name for pdf in uploaded_pdfs]
    pdf_hash = hashlib.sha256()
    for pdf in uploaded_pdfs:
        pdf_hash.update(pdf.name.encode("utf-8"))
        pdf_hash.update(pdf.getvalue())
    pdf_id = pdf_hash.hexdigest()

    if st.session_state.get("pdf_id") != pdf_id:
        pdf_chunks = load_pdf_chunks(uploaded_pdfs)
        if pdf_chunks:
            embedding_model = load_embedding_model()
            pdf_embeddings = embed_chunks(pdf_chunks, embedding_model)
        st.session_state.pdf_chunks = pdf_chunks
        st.session_state.pdf_embeddings = pdf_embeddings
        st.session_state.pdf_id = pdf_id
    else:
        pdf_chunks = st.session_state.pdf_chunks
        pdf_embeddings = st.session_state.pdf_embeddings
        if pdf_chunks:
            embedding_model = load_embedding_model()

    if pdf_embeddings is None:
        st.warning("I couldn't read text from these PDFs. Scanned PDFs need OCR first.")
    else:
        st.sidebar.success(f"{len(pdf_names)} PDF file(s) ready")
else:
    st.session_state.pdf_chunks = []
    st.session_state.pdf_embeddings = None
    st.session_state.pdf_id = None

# Give the agent its model, tools, uploaded PDFs, and memory.
tools = build_tools(pdf_chunks, pdf_embeddings, embedding_model, pdf_names)
agent = build_agent(st.session_state.memory, tools)

st.title("QuickChat: AI Research & Document Assistant")
st.caption("Ask a question, search the web, calculate, or explore your PDFs.")
st.divider()

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Send each question to the agent and display streamed text as it arrives.
if question := st.chat_input("Ask anything"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.memory_ready:
        messages = [{"role": "user", "content": question}]
    else:
        # After a restart, restore saved messages into the new in-memory checkpointer.
        messages = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.history
        ]

    answer = ""
    with st.chat_message("assistant"):
        answer_area = st.empty()
        events = agent.stream(
            {"messages": messages},
            config={"configurable": {"thread_id": st.session_state.thread_id}},
            stream_mode="messages",
        )

        for chunk, metadata in events:
            if metadata.get("langgraph_node") == "tools":
                tool_name = getattr(chunk, "name", "unknown tool")
                if tool_name == "run":
                    tool_name = "Google Search"
                with st.expander(f"Tool used: {tool_name}"):
                    st.write(chunk.content)

            if metadata.get("langgraph_node") == "model" and isinstance(chunk.content, str):
                answer += chunk.content
                answer_area.markdown(answer + "▍")

        answer_area.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})
    st.session_state.memory_ready = True
    save_chat(st.session_state.thread_id, st.session_state.history)

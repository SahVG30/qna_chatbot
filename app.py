import os
import hashlib
from io import BytesIO
import json
import uuid
from pathlib import Path
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.documents import Document
from langchain.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util


load_dotenv()
st.set_page_config(page_title="Quick Answer", page_icon="⚡")
CHAT_FILE = Path(__file__).with_name("chat_history.json")


def save_chat():
    """Save this chat's visible messages and memory thread to a local file."""
    chat_data = {
        "thread_id": st.session_state.thread_id,
        "history": st.session_state.history,
    }
    CHAT_FILE.write_text(json.dumps(chat_data, indent=2), encoding="utf-8")


def load_chat():
    """Load the last chat, or start a new one if no saved chat exists."""
    if CHAT_FILE.exists():
        chat_data = json.loads(CHAT_FILE.read_text(encoding="utf-8"))
        return chat_data["thread_id"], chat_data["history"]
    return str(uuid.uuid4()), []

if not os.getenv("GROQ_API_KEY") or not os.getenv("SERPER_API_KEY"):
    st.info("Add GROQ_API_KEY and SERPER_API_KEY to your .env file, then restart the app.")
    st.stop()

# 1. Create the language model.
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    streaming=True,
)

# 2. Create the tools the agent can use.
search = GoogleSerperAPIWrapper()
pdf_chunks = []
pdf_embeddings = None
embedding_model = None
pdf_names = []


@st.cache_resource
def get_embedding_model():
    """Load one small local model and reuse it across Streamlit reruns."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@tool
def search_uploaded_pdf(query: str) -> str:
    """Search the uploaded PDF and return relevant text with page numbers."""
    if not pdf_chunks or pdf_embeddings is None:
        return "No PDF is uploaded."

    query_embedding = embedding_model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, pdf_embeddings)[0]
    best_chunks = scores.argsort(descending=True)[:3].tolist()
    return "\n\n".join(
        f"Source: {pdf_chunks[index].metadata.get('source', 'PDF')}, "
        f"page {pdf_chunks[index].metadata.get('page', '?')}: "
        f"{pdf_chunks[index].page_content}"
        for index in best_chunks
    )


@tool
def list_uploaded_pdfs() -> str:
    """List the names and count of PDFs currently uploaded in this chat."""
    if not pdf_names:
        return "No PDF files are uploaded."
    return f"{len(pdf_names)} PDF files uploaded: {', '.join(pdf_names)}"


@tool
def calculator(
    a: float,
    b: float,
    operation: Literal["add", "subtract", "multiply", "divide"],
) -> float:
    """Calculate one basic operation using two numbers."""
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero.")
        return a / b
    raise ValueError("Choose add, subtract, multiply, or divide.")


tools = [search.run, calculator, search_uploaded_pdf, list_uploaded_pdfs]

# 3. Keep the checkpointer and chat history between Streamlit reruns.
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
if "history" not in st.session_state or "thread_id" not in st.session_state:
    st.session_state.thread_id, st.session_state.history = load_chat()
if "memory_ready" not in st.session_state:
    st.session_state.memory_ready = False

with st.sidebar:
    uploaded_pdfs = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("Clear chat"):
        st.session_state.history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.memory = InMemorySaver()
        st.session_state.memory_ready = False
        save_chat()
        st.rerun()

# 4. Read the PDF, split it into chunks, and create an embedding for each chunk.
if uploaded_pdfs:
    pdf_names = [uploaded_pdf.name for uploaded_pdf in uploaded_pdfs]
    embedding_model = get_embedding_model()
    pdf_hash = hashlib.sha256()
    for uploaded_pdf in uploaded_pdfs:
        pdf_hash.update(uploaded_pdf.name.encode("utf-8"))
        pdf_hash.update(uploaded_pdf.getvalue())
    pdf_id = pdf_hash.hexdigest()

    if st.session_state.get("pdf_id") != pdf_id:
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = []
        for uploaded_pdf in uploaded_pdfs:
            reader = PdfReader(BytesIO(uploaded_pdf.getvalue()))
            pages = [
                Document(
                    page_content=page.extract_text() or "",
                    metadata={"source": uploaded_pdf.name, "page": number},
                )
                for number, page in enumerate(reader.pages, start=1)
            ]
            pages = [page for page in pages if page.page_content.strip()]
            chunks.extend(splitter.split_documents(pages))

        chunk_texts = [chunk.page_content for chunk in chunks]
        st.session_state.pdf_chunks = chunks
        st.session_state.pdf_embeddings = (
            embedding_model.encode(chunk_texts, convert_to_tensor=True) if chunks else None
        )
        st.session_state.pdf_id = pdf_id
        st.session_state.pdf_names = [uploaded_pdf.name for uploaded_pdf in uploaded_pdfs]

    pdf_chunks = st.session_state.pdf_chunks
    pdf_embeddings = st.session_state.pdf_embeddings
    if pdf_embeddings is None:
        st.warning("I couldn't read text from these PDFs. Scanned PDFs need OCR first.")
    else:
        file_names = ", ".join(st.session_state.pdf_names)
        st.sidebar.success(f"Ready to search: {file_names}")
else:
    pdf_names = []
    st.session_state.pdf_chunks = []
    st.session_state.pdf_embeddings = None
    st.session_state.pdf_id = None
    st.session_state.pdf_names = []
    pdf_chunks = []
    pdf_embeddings = None

# 5. Create the agent with the model, tools, and memory.
agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer=st.session_state.memory,
    system_prompt=(
        "You are a helpful Q&A assistant. Use Google Search for current information. "
        "For questions about PDF content, use search_uploaded_pdf and cite the source filename and page number. "
        "For questions about how many PDFs are uploaded or their names, use list_uploaded_pdfs."
    ),
)

st.subheader("Quick Answer — Answers at the speed of thought")

# Show earlier messages from this chat.
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. Take a question, send it to the agent, and stream the answer.
if question := st.chat_input("Ask anything"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer = ""
    with st.chat_message("assistant"):
        answer_area = st.empty()
        if st.session_state.memory_ready:
            messages = [{"role": "user", "content": question}]
        else:
            # After an app restart, replay the saved chat into the new memory.
            messages = [
                {"role": item["role"], "content": item["content"]}
                for item in st.session_state.history
            ]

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
                tool_result = str(chunk.content)
                if len(tool_result) > 300:
                    tool_result = tool_result[:300] + "…"
                st.caption(f"🔧 Tool used: {tool_name} → {tool_result}")

            if metadata.get("langgraph_node") == "model" and isinstance(chunk.content, str):
                answer += chunk.content
                answer_area.markdown(answer + "▍")

        answer_area.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})
    st.session_state.memory_ready = True
    save_chat()

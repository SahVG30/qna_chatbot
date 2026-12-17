import os
import uuid
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()
st.set_page_config(page_title="Quick Answer", page_icon="⚡")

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


tools = [search.run, calculator]

# 3. Keep the checkpointer and chat history between Streamlit reruns.
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
if "history" not in st.session_state:
    st.session_state.history = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# 4. Create the agent with the model, tool, and memory.
agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer=st.session_state.memory,
    system_prompt="You are a helpful Q&A assistant. Use Google Search for current information.",
)

st.subheader("Quick Answer — Answers at the speed of thought")

# Show earlier messages from this chat.
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Take a question, send it to the agent, and stream the answer.
if question := st.chat_input("Ask anything"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer = ""
    with st.chat_message("assistant"):
        answer_area = st.empty()
        events = agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            config={"configurable": {"thread_id": st.session_state.thread_id}},
            stream_mode="messages",
        )

        for chunk, metadata in events:
            if metadata.get("langgraph_node") == "tools":
                tool_name = getattr(chunk, "name", "unknown tool")
                st.caption(f"🔧 Tool used: {tool_name} → {chunk.content}")

            if metadata.get("langgraph_node") == "model" and isinstance(chunk.content, str):
                answer += chunk.content
                answer_area.markdown(answer + "▍")

        answer_area.markdown(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})

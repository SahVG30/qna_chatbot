"""Create the language model and LangChain agent."""

from langchain.agents import create_agent
from langchain_groq import ChatGroq


def build_agent(memory, tools):
    """Connect Groq, the available tools, and conversation memory."""
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        streaming=True,
    )
    return create_agent(
        model=model,
        tools=tools,
        checkpointer=memory,
        system_prompt=(
            "You are a helpful Q&A assistant. Use Google Search for current information. "
            "For questions about PDF content, use search_uploaded_pdf and cite the source "
            "filename and page number. For questions about uploaded PDF names or count, "
            "use list_uploaded_pdfs."
        ),
    )

"""Tools the agent can choose to use."""

from typing import Literal

from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper

from quickchat.pdf_search import find_relevant_chunks, list_indexed_pdf_names


def build_tools(embedding_model):
    """Build tools using PDFs stored in the persistent local index."""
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

    @tool
    def search_uploaded_pdf(query: str) -> str:
        """Search uploaded PDFs and return relevant text with source pages."""
        documents = find_relevant_chunks(query, embedding_model)
        if not documents:
            return "No readable PDF text is uploaded."
        return "\n\n".join(
            f"Source: {doc.metadata.get('source', 'PDF')}, "
            f"page {doc.metadata.get('page', '?')}: {doc.page_content}"
            for doc in documents
        )

    @tool
    def list_uploaded_pdfs() -> str:
        """List the names and count of PDFs stored in the local index."""
        pdf_names = list_indexed_pdf_names()
        if not pdf_names:
            return "No PDF files are uploaded."
        return f"{len(pdf_names)} PDF files uploaded: {', '.join(pdf_names)}"

    return [search.run, calculator, search_uploaded_pdf, list_uploaded_pdfs]

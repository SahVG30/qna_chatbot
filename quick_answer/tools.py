"""Tools the agent can choose to use."""

from typing import Literal

from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper

from quick_answer.pdf_search import find_relevant_chunks


def build_tools(pdf_chunks, pdf_embeddings, embedding_model, pdf_names):
    """Build tools using the PDFs currently uploaded in the app."""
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
        documents = find_relevant_chunks(
            query, pdf_chunks, pdf_embeddings, embedding_model
        )
        if not documents:
            return "No readable PDF text is uploaded."
        return "\n\n".join(
            f"Source: {doc.metadata.get('source', 'PDF')}, "
            f"page {doc.metadata.get('page', '?')}: {doc.page_content}"
            for doc in documents
        )

    @tool
    def list_uploaded_pdfs() -> str:
        """List the names and count of PDFs currently uploaded in this chat."""
        if not pdf_names:
            return "No PDF files are uploaded."
        return f"{len(pdf_names)} PDF files uploaded: {', '.join(pdf_names)}"

    return [search.run, calculator, search_uploaded_pdf, list_uploaded_pdfs]

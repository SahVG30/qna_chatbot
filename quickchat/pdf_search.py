"""Load PDF text, create embeddings, and find relevant passages."""

from functools import lru_cache
from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load and reuse the local model used to embed PDF text."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def load_pdf_chunks(uploaded_pdfs):
    """Extract each PDF page and split its text into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = []

    for uploaded_pdf in uploaded_pdfs:
        reader = PdfReader(BytesIO(uploaded_pdf.getvalue()))
        pages = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": uploaded_pdf.name, "page": page_number},
            )
            for page_number, page in enumerate(reader.pages, start=1)
        ]
        text_pages = [page for page in pages if page.page_content.strip()]
        chunks.extend(splitter.split_documents(text_pages))

    return chunks


def embed_chunks(chunks, model):
    """Turn each text chunk into a vector once when the PDF is uploaded."""
    texts = [chunk.page_content for chunk in chunks]
    return model.encode(texts, convert_to_tensor=True) if texts else None


def find_relevant_chunks(query, chunks, chunk_embeddings, model, count=3):
    """Embed a question and return the chunks with the highest cosine scores."""
    if not chunks or chunk_embeddings is None or model is None:
        return []

    query_embedding = model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, chunk_embeddings)[0]
    best_indexes = scores.argsort(descending=True)[:count].tolist()
    return [chunks[index] for index in best_indexes]

"""Load PDF text, persist its vectors, and find relevant passages."""

import hashlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import chromadb
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


VECTOR_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_NAME = "uploaded_pdf_chunks"


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load and reuse the local model used to embed PDF text."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def load_vector_collection():
    """Open a local Chroma collection that persists across app restarts."""
    client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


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
        chunks.extend(splitter.split_documents(
            [page for page in pages if page.page_content.strip()]
        ))

    return chunks


def index_pdf_chunks(chunks, model):
    """Embed chunks and add them to persistent storage, replacing duplicates."""
    if not chunks:
        return 0

    collection = load_vector_collection()
    # Replace chunks for each uploaded filename so edited PDFs do not leave
    # passages from an older version in the persistent index.
    for source in {chunk.metadata.get("source", "PDF") for chunk in chunks}:
        collection.delete(where={"source": source})

    ids = []
    for chunk in chunks:
        identity = "\0".join((
            chunk.metadata.get("source", "PDF"),
            str(chunk.metadata.get("page", "?")),
            chunk.page_content,
        ))
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    embeddings = model.encode(
        [chunk.page_content for chunk in chunks], normalize_embeddings=True
    ).tolist()
    unique_rows = {}
    for identity, chunk, embedding in zip(ids, chunks, embeddings):
        unique_rows[identity] = (chunk, embedding)
    collection.upsert(
        ids=list(unique_rows),
        documents=[row[0].page_content for row in unique_rows.values()],
        metadatas=[row[0].metadata for row in unique_rows.values()],
        embeddings=[row[1] for row in unique_rows.values()],
    )
    return len(chunks)


def find_relevant_chunks(query, model, count=3):
    """Return the most similar passages from the persistent PDF collection."""
    collection = load_vector_collection()
    if collection.count() == 0:
        return []

    query_embedding = model.encode(query, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(count, collection.count()),
        include=["documents", "metadatas"],
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    return [
        Document(page_content=content, metadata=metadata or {})
        for content, metadata in zip(documents, metadatas)
    ]


def list_indexed_pdf_names():
    """Return unique PDF names currently stored in the persistent index."""
    collection = load_vector_collection()
    if collection.count() == 0:
        return []
    result = collection.get(include=["metadatas"])
    return sorted({
        metadata["source"]
        for metadata in result.get("metadatas", [])
        if metadata and metadata.get("source")
    })

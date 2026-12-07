from pathlib import Path
from uuid import uuid4

import chromadb
from chromadb.utils import embedding_functions


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
_embedding_function = None
_default_collection = None


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using the project chunking rule."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Use size > overlap >= 0.")
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_function():
    """Return the Sentence Transformers MiniLM embedding function."""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )
    return _embedding_function


def read_policy_chunks(size=400, overlap=60):
    """Read policy files and return their chunks with source metadata."""
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for number, content in enumerate(chunk_text(text, size, overlap)):
            chunks.append(
                {
                    "id": f"{path.name}_{number}",
                    "source": path.name,
                    "chunk": number,
                    "text": content,
                }
            )
    return chunks


def build_collection(size=400, overlap=60):
    """Build a fresh in-memory Chroma collection with cosine distance."""
    global _default_collection
    chunks = read_policy_chunks(size, overlap)
    client = chromadb.Client()
    collection = client.create_collection(
        name=f"policy_chunks_{size}_{overlap}_{uuid4().hex[:8]}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=get_embedding_function(),
    )
    collection.add(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        metadatas=[
            {"source": item["source"], "chunk": item["chunk"]}
            for item in chunks
        ],
    )
    if size == 400 and overlap == 60:
        _default_collection = collection
    return client, collection, chunks


def retrieve(query, k=3, collection=None):
    """Return the nearest policy chunks with cosine similarity scores."""
    if collection is None:
        if _default_collection is None:
            build_collection()
        collection = _default_collection
    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        matches.append(
            {
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "similarity": 1 - distance,
                "text": document,
            }
        )
    return matches


def answer(question, threshold=0.32, collection=None):
    """Answer from retrieved context or return the exact low-confidence fallback."""
    from llm_client import call_llm

    matches = retrieve(question, k=3, collection=collection)
    if not matches or matches[0]["similarity"] < threshold:
        return {
            "answer": "I don't have enough information to answer that.",
            "sources": [item["source"] for item in matches],
        }

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}" for item in matches
    )
    user_message = f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    answer_text = call_llm(
        [
            {
                "role": "system",
                "content": (
                    "POLICY ASSISTANT. Answer using only the context below. "
                    "If the context does not contain the answer, say you do not "
                    "have enough information."
                ),
            },
            {"role": "user", "content": user_message},
        ]
    )
    return {
        "answer": answer_text,
        "sources": [item["source"] for item in matches],
    }
